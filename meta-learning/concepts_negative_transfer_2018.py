"""
Wang, Dai, Poczos, Carbonell (2018) — "Characterizing and Avoiding Negative Transfer"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
import numpy as np


# ── Transfer learning setup ────────────────────────────────────────────────────
# §3: labeled source set S, labeled target set T_l, unlabeled target set T_u.
# Transfer learning algorithm A takes (S, T) as input, outputs hypothesis h = A(S, T).
# Goal: h should improve over the target-only baseline A(∅, T).

@dataclass
class TransferSetup:
    """
    §3: notation for the transfer learning problem.
    P_S(X,Y): source joint distribution.
    P_T(X,Y): target joint distribution.
    """
    n_source:         int     # n_s — labeled source samples (n_s >> n_l)
    n_labeled_target: int     # n_l — labeled target samples
    n_unlabeled:      int     # n_u — unlabeled target samples


# ── Negative Transfer Condition (NTC) ─────────────────────────────────────────
# §3 Eq. (3): negative transfer occurs when using the source *hurts* compared to
# using only the target data with the same algorithm.
# NTC: R_{P_T}(A(S, T)) >= R_{P_T}(A(∅, T))
# (NTG = Negative Transfer Gap = R_{P_T}(A(∅, T)) - R_{P_T}(A(S, T))
# Positive NTG → negative transfer occurred.)
#
# Key design choices:
# 1. Algorithm-specific: compare A with vs. without source, not across algorithms.
# 2. Same algorithm: prevents attributing performance gaps to algorithm differences.
# 3. Tractable: both terms can be measured at test time.

@dataclass
class NegativeTransferGap:
    """
    §3: measures negative transfer for a specific algorithm A.
    NTG > 0 → negative transfer; NTG ≤ 0 → positive transfer or neutral.
    """
    algorithm_name:          str
    risk_with_source:        float   # R_{P_T}(A(S, T)) — error using source + target
    risk_without_source:     float   # R_{P_T}(A(∅, T)) — error using only target

    @property
    def ntg(self) -> float:
        """Negative Transfer Gap (§3 Eq. 4). Positive → negative transfer occurred."""
        return self.risk_without_source - self.risk_with_source

    @property
    def negative_transfer_occurred(self) -> bool:
        """NTC is satisfied (§3 Eq. 3): source data hurt the target performance."""
        return self.ntg > 0.0


# ── Three factors causing negative transfer ───────────────────────────────────
# §3: three aspects underlying negative transfer.

@dataclass
class Factor1_DistributionDivergence:
    """
    §3 Factor 1: distribution shift between P_S(X,Y) and P_T(X,Y) is the root cause.
    The larger the divergence, the more likely negative transfer.
    Paper controls this via perturbation rates ε_x (marginal) and ε_y (conditional).
    """
    marginal_divergence:     float   # ε_x — perturbation rate on input X
    conditional_divergence:  float   # ε_y — perturbation rate on label Y
    note: str = "increasing ε_x or ε_y increases NTG for all tested methods"


@dataclass
class Factor2_TargetDataSize:
    """
    §3 Factor 2: amount of labeled target data has a dual effect on NTG.
    With zero labeled target data: negative transfer unlikely (weak target-only baseline).
    With many labeled target data: even slight divergence can trigger negative transfer.
    Negative transfer is *relative* to the target-only baseline strength.
    """
    n_labeled_target: int    # L_%  percentage of target data that is labeled
    note: str = (
        "negative transfer is more likely with more labeled target data, "
        "because the target-only baseline grows stronger"
    )


@dataclass
class Factor3_AlgorithmChoice:
    """
    §3 Factor 3: different algorithms have different robustness to negative transfer.
    Findings (§5 Table 2):
    - MMD-based methods (DAN) → smaller NTG than adversarial (DANN).
    - GTA (generator + discriminator) → most robust.
    - ADDA → largest NTG (separate feature extractors over-match domains).
    """
    algorithm_sensitivity: dict[str, str] = None  # type: ignore

    def __post_init__(self) -> None:
        self.algorithm_sensitivity = {
            "KMM":  "small NTG — instance reweighting ignores irrelevant source",
            "TCA":  "larger NTG — feature selection doesn't filter unrelated samples",
            "DAN":  "moderate NTG — MMD less aggressive than adversarial matching",
            "DANN": "larger NTG — better domain matching causes more severe neg. transfer",
            "ADDA": "largest NTG — two separate feature extractors over-match",
            "GTA":  "smallest NTG — generator + discriminator + label info most robust",
        }


# ── Domain Adversarial Neural Network (DANN) baseline ─────────────────────────
# §4.1: DANN uses a GAN to align marginal feature distributions P(F(X_S)) ≈ P(F(X_T)).
# Limitation: implicitly assumes every source sample is equally useful.
# If P_S(Y|x_s) ≠ P_T(Y|x_t) for some x_s, aligning features can hurt target performance.

@dataclass
class DANNObjective:
    """
    §4.1: DANN loss = supervised classification + adversarial domain alignment.
    L = L_CLF(F, C; S, T_l) + μ * L_ADV(F, D; T_u, S)
    Flaw: assumes all source samples can be usefully aligned to some target sample.
    """
    mu: float = 1.0   # trade-off between classification and adversarial alignment

    def loss(
        self,
        l_clf: float,    # classification loss on source and labeled target
        l_adv: float,    # adversarial domain-alignment loss
    ) -> float:
        return l_clf + self.mu * l_adv


# ── Discriminator Gate: density ratio estimation ──────────────────────────────
# §4.2: key contribution — reweight each source sample by its density ratio
# P_T(x,y) / P_S(x,y) to filter out samples with low similarity to the target.
#
# Density ratio via GAN discriminator D(x,y):
#   Optimal D*(x,y) = P_T(x,y) / (P_T(x,y) + P_S(x,y))
# → weight = D*(x,y) / (1 - D*(x,y)) = P_T(x,y) / P_S(x,y)
#
# Gated classification loss (Eq. 5):
#   L_gated_CLF = E_{(x_s,y_s)~S}[ (P_T/P_S)(x_s,y_s) * L_CLF(F(x_s), y_s) ]

def density_ratio_from_discriminator(
    discriminator_output: float,   # D(x,y) — probability that sample is from target
) -> float:
    """
    §4.2: density ratio P_T(x,y) / P_S(x,y) derived from the optimal discriminator.
    Higher ratio → source sample more similar to target → higher weight.
    """
    eps = 1e-7
    d = np.clip(discriminator_output, eps, 1.0 - eps)
    return float(d / (1.0 - d))


def gated_classification_loss(
    source_losses:        np.ndarray,   # per-sample classification loss L_CLF(F(x_s), y_s)
    discriminator_outputs: np.ndarray,  # D(x_s, y_s) for each source sample
    lambda_scale:         float = 1.0,  # λ — scale factor for density ratio
) -> float:
    """
    §4.2 Eq. (5): reweight source samples by density ratio before classification loss.
    Samples with low P_T/P_S weight are effectively filtered out.
    """
    ratios = np.array([density_ratio_from_discriminator(d) for d in discriminator_outputs])
    weights = np.clip(lambda_scale * ratios, 0.0, None)
    return float(np.mean(weights * source_losses))


# ── Joint discriminator for augmented adversarial objective ──────────────────
# §4.2 Eq. (6): standard adversarial loss uses marginal discriminator D(F(x)).
# Augmented: D(F(x), y) estimates joint P_T(x,y) / (P_T(x,y) + P_S(x,y)).
# Benefits: matching joint distributions subsumes matching marginals;
#           unlabeled target can still be used via a dummy label ỹ = ∅.

@dataclass
class JointDiscriminator:
    """
    §4.2: discriminator takes both feature F(x) and label y as inputs.
    Acts simultaneously as marginal discriminator (via dummy label ỹ)
    and joint discriminator (via real labels when available).
    """
    accepts_dummy_label: bool = True   # ỹ=∅ for unlabeled target samples
    note: str = (
        "joint matching subsumes marginal matching in theory; "
        "in practice uses labeled target data for joint term and "
        "unlabeled target for marginal term (since labeled data is scarce)"
    )


# ── Proposed method: gated DANN ───────────────────────────────────────────────
# §4.2 Eq. (7): full objective combines gated classification + augmented adversarial.
# Applied to DANN, ADDA, PADA, GTA, DAN, DCORAL (6 base methods in experiments §5).

@dataclass
class GatedDANN:
    """
    §4.2: DANN + discriminator gate.  The gate filters harmful source samples.
    lambda_: scale on density ratio (set to 1 in all experiments).
    mu:      progressive schedule from 0 to 1 (same as DANN).
    """
    mu:      float = 1.0    # adversarial alignment weight
    lambda_: float = 1.0   # density ratio scaling factor

    def total_loss(
        self,
        l_gated_clf:  float,   # gated classification loss (Eq. 5)
        l_augmented_adv: float, # augmented adversarial loss (Eq. 6)
    ) -> float:
        """§4.2 Eq. (7): full gated DANN objective."""
        return l_gated_clf + self.mu * l_augmented_adv


# ── Perturbation controls for experiment ──────────────────────────────────────
# §5.2: to observe negative transfer, paper introduces perturbation rates ε_x and ε_y.
# ε_x: marginal divergence — each source image gets Bernoulli(ε_x) noise perturbation.
# ε_y: conditional divergence — each source label gets Bernoulli(ε_y) random flip.
# As ε_x or ε_y → 1, NTG increases and negative transfer becomes more severe.

@dataclass
class PerturbationControl:
    """§5.2: experimental manipulation of domain divergence between source and target."""
    epsilon_x: float   # marginal perturbation rate; 0 = same distribution, 1 = fully noisy
    epsilon_y: float   # label perturbation rate; 0 = correct labels, 1 = all random
    l_percent:  float  # percentage of target training data that is labeled

    def expected_transfer_direction(self) -> str:
        """Heuristic: high ε → negative transfer more likely."""
        if self.epsilon_x > 0.5 or self.epsilon_y > 0.3:
            return "negative transfer likely"
        if self.epsilon_x == 0.0 and self.epsilon_y == 0.0:
            return "positive transfer expected"
        return "ambiguous"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ntg_computation() -> None:
    # §3: positive NTG → source hurt target performance
    # DANN on office-home task with ε_x=0.5
    gap = NegativeTransferGap(
        algorithm_name="DANN",
        risk_with_source=0.72,    # accuracy 72% with source data
        risk_without_source=0.68, # accuracy 68% target-only (error = 1 - acc)
    )
    # NTG = 0.68 - 0.72 = -0.04 (negative → positive transfer, source helped)
    assert abs(gap.ntg - (-0.04)) < 1e-9
    assert not gap.negative_transfer_occurred


def test_example_ntg_negative_transfer() -> None:
    # §5: with high ε_x, source data hurts target (positive NTG)
    gap = NegativeTransferGap(
        algorithm_name="DANN",
        risk_with_source=0.55,     # worse with noisy source
        risk_without_source=0.65,  # target-only is better
    )
    assert gap.ntg > 0.0
    assert gap.negative_transfer_occurred


def test_example_density_ratio() -> None:
    # §4.2: D=0.5 → source and target equally likely → ratio=1 (neutral weight)
    ratio_neutral = density_ratio_from_discriminator(0.5)
    assert abs(ratio_neutral - 1.0) < 1e-6

    # D=0.9 → sample much more likely from target → high weight (useful source sample)
    ratio_high = density_ratio_from_discriminator(0.9)
    assert ratio_high > 1.0

    # D=0.1 → sample much more likely from source → low weight (filter out)
    ratio_low = density_ratio_from_discriminator(0.1)
    assert ratio_low < 1.0


def test_example_gated_loss() -> None:
    # §4.2: source samples with low density ratio get lower weight in classification loss
    losses = np.array([0.5, 0.5, 0.5])
    d_outputs = np.array([0.9, 0.5, 0.1])   # high/neutral/low target likelihood
    gated = gated_classification_loss(losses, d_outputs)
    uniform = float(np.mean(losses))
    # gated loss differs from uniform because samples are reweighted
    assert isinstance(gated, float)
    assert abs(gated - uniform) > 0.01


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal NTC derivation in Appendix — shows algorithm-agnostic NTC is
#            never satisfiable (degenerate algorithm proof); algebra in §App.A
# uncovered: t-SNE visualization of feature distributions (§5.3) — qualitative result;
#            shows gated model aligns target clusters better than vanilla DANN
# uncovered: DAN, DCORAL, GTA, ADDA, PADA details — these are baseline algorithms
#            whose gated versions are evaluated; Discriminator Gate applies generically
# uncovered: Office-31, Office-Home, VisDA dataset details — standard benchmarks;
#            dataset setup is not part of the paper's theoretical contribution
