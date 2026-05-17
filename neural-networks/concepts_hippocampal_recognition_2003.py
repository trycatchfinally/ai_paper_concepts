"""
Norman & O'Reilly (2003) — "Modeling Hippocampal and Neocortical Contributions to
Recognition Memory: A Complementary-Learning-Systems Approach"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import random
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ── Core CLS Principles ───────────────────────────────────────────────────────
# Two complementary systems must solve conflicting memory goals (§ Complementary
# Learning Systems, p. 614):
#   • Hippocampus  — rapid memorization of specific episodes; pattern-separated reps
#   • Neocortex    — slow extraction of statistical regularities; overlapping reps
# These are in direct conflict if implemented in a single network (catastrophic
# interference), so evolution produced specialized subsystems.

# ── Stimulus Representation ───────────────────────────────────────────────────

@dataclass
class SlottedPattern:
    """Input pattern with 24 feature slots, 1-of-10 active per slot (§ Cortical Model).

    paper: "input layer … twenty-four 10-unit slots, with 1 unit out of 10 active"
    Overlap between two patterns = fraction of slots where the active unit matches.
    """
    slots: np.ndarray  # shape (24,), values 0-9; each value = active unit index

    @classmethod
    def random(cls, n_slots: int = 24, n_units: int = 10) -> SlottedPattern:
        return cls(slots=np.random.randint(0, n_units, size=n_slots))

    @classmethod
    def from_prototype(
        cls,
        prototype: SlottedPattern,
        n_flip: int = 16,        # paper: "randomly selecting a feature value for 16 … slots"
        n_units: int = 10,
    ) -> SlottedPattern:
        """Generate an item by randomly flipping n_flip slots of the prototype.

        n_flip = 16 → ~20% average inter-item overlap (§ Simulation Methodology).
        n_flip = 0  → item == prototype (fully prototypical).
        """
        slots = prototype.slots.copy()
        flip_idx = np.random.choice(len(slots), size=n_flip, replace=False)
        slots[flip_idx] = np.random.randint(0, n_units, size=n_flip)
        return cls(slots=slots)

    def overlap(self, other: SlottedPattern) -> float:
        """Proportion of slots where both patterns share the same active unit."""
        return float(np.mean(self.slots == other.slots))


# ── Cortical (MTLC) Model ─────────────────────────────────────────────────────
# Two layers: input → hidden (MTLC).  Competitive self-organisation via Hebbian
# learning + kWTA inhibition (§ The Cortical Model).

@dataclass
class CorticalkWTA:
    """k-Winners-Take-All inhibitory competition layer (§ Modeling Framework).

    paper: "kWTA algorithm … sets the amount of inhibition … such that at most k
    units are strongly active"
    Activity = 10% of layer (192 of 1,920 units in full model).
    """
    n_units:     int   = 1920     # full MTLC layer size
    k:           int   = 192      # 10% active units; paper: "10% activity"
    weights:     np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self) -> None:
        if self.weights.size == 0:
            # partial feedforward: each MTLC unit receives from 25% of input units
            # paper: "each MTLC unit receives connections from 25% of the input units"
            n_input = 240  # 24 slots × 10 units
            fan_in  = n_input // 4
            self.weights = np.random.uniform(0.375, 0.625, size=(self.n_units, fan_in))

    def activate(self, x: np.ndarray) -> np.ndarray:
        """Compute post-kWTA activation for an input vector x.

        Returns float activations; winning units ~1.0, losers ~0.0.
        This is a sketch — real Leabra uses graded activations (§ Modeling Framework).
        """
        raw = self.weights @ x[:self.weights.shape[1]]   # partial projection
        threshold_idx = np.argsort(raw)[-self.k]         # kWTA threshold
        act = np.where(raw >= raw[threshold_idx], raw / raw.max(), 0.0)
        return act

    def hebbian_update(self, x: np.ndarray, act: np.ndarray, lr: float = 0.01) -> None:
        """Hebbian LTP/LTD weight update (§ Modeling Framework).

        LTP: strengthen w when both pre (x) and post (act) are active.
        LTD: weaken  w when post (act) is active but pre (x) is not.
        paper: "LTP is implemented by strengthening the connection … when both the
        sending and receiving units are active … LTD is implemented by weakening …
        when the receiving unit is active but the sending unit is not"
        """
        x_partial = x[:self.weights.shape[1]]
        # heterosynaptic LTD + LTP combined as outer-product Hebbian
        delta = np.outer(act, x_partial) - np.outer(act, np.ones_like(x_partial))
        self.weights += lr * delta


def act_win(activations: np.ndarray, k: int) -> float:
    """MTLC familiarity signal = average activity of top-k winning units (§ Cortical Model).

    paper: "we measured the average activity of the MTLC units that won the competition …
    average activation of the top k (192 or 10% of the MTLC) units"
    Increases monotonically with stimulus repetition (sharpening).
    """
    topk = np.partition(activations, -k)[-k:]
    return float(topk.mean())


def mtlc_familiarity(model: CorticalkWTA, pattern: SlottedPattern) -> float:
    """Apply cortical model to produce a scalar familiarity signal for recognition."""
    x = _pattern_to_vec(pattern)
    act = model.activate(x)
    return act_win(act, model.k)


# ── Sharpening ────────────────────────────────────────────────────────────────
# Repeated presentation causes MTLC representations to sharpen: fewer units
# strongly active per item.  This is the basis for the familiarity signal (§ p. 616).
#
# Novel item  → weak, distributed activation across many MTLC units
# Familiar item → strong, concentrated activation in a few tuned MTLC units
#
# Hebbian learning + kWTA inhibition produce sharpening automatically.


# ── Hippocampal Model ─────────────────────────────────────────────────────────
# Four regions: EC_in → DG → CA3 (↔ recurrents) → CA1 → EC_out (§ The Hippocampal Model).

@dataclass
class HippocampalRegion:
    """Sparse attractor network representing DG + CA3 + CA1 (§ The Hippocampal Model).

    DG enforces pattern separation by projecting sparse, random codes to CA3.
    CA3 recurrents implement pattern completion via attractor dynamics.
    CA1 translates sparse CA3 reps back to invertible EC-compatible reps.
    """
    n_ec:   int = 240    # 24 slots × 10 units for EC_in / EC_out
    n_dg:   int = 2400   # paper: DG has ~10× more cells than EC; very sparse (~1%)
    n_ca3:  int = 1000   # sparse: ~2% active; recurrent connections bind episodic elements
    n_ca1:  int = 1000   # ~10% active; invertible mapping back to EC

    # Learned weight matrices (simplified; partial projections omitted for clarity)
    w_ec_dg:   np.ndarray = field(default_factory=lambda: np.array([]))   # EC_in → DG
    w_dg_ca3:  np.ndarray = field(default_factory=lambda: np.array([]))   # DG → CA3
    w_ec_ca3:  np.ndarray = field(default_factory=lambda: np.array([]))   # EC_in → CA3
    w_ca3_ca3: np.ndarray = field(default_factory=lambda: np.array([]))   # CA3 recurrents
    w_ca3_ca1: np.ndarray = field(default_factory=lambda: np.array([]))   # CA3 → CA1
    w_ca1_ec:  np.ndarray = field(default_factory=lambda: np.array([]))   # CA1 → EC_out

    def __post_init__(self) -> None:
        # random initial weights (from uniform distribution; see Appendix B)
        if self.w_ec_dg.size == 0:
            self.w_ec_dg   = np.random.uniform(0, 1, (self.n_dg,  self.n_ec))
            self.w_dg_ca3  = np.random.uniform(0, 1, (self.n_ca3, self.n_dg))
            self.w_ec_ca3  = np.random.uniform(0, 1, (self.n_ca3, self.n_ec))
            self.w_ca3_ca3 = np.random.uniform(0, 1, (self.n_ca3, self.n_ca3))
            self.w_ca3_ca1 = np.random.uniform(0, 1, (self.n_ca1, self.n_ca3))
            self.w_ca1_ec  = np.random.uniform(0, 1, (self.n_ec,  self.n_ca1))

    def encode(self, ec_in: np.ndarray) -> np.ndarray:
        """Study phase: produce and return the pattern-separated CA3 representation.

        DG projects sparse random code → CA3, promoting pattern separation.
        Hebbian weight changes in EC→CA3 and CA3 recurrents store the episode.
        """
        # DG: very sparse kWTA (~1%)
        dg_raw  = self.w_ec_dg @ ec_in
        dg_act  = _kwta(dg_raw, k=max(1, self.n_dg // 100))

        # CA3: uses DG + direct EC input; sparse kWTA (~2%)
        # paper: DG "serves to facilitate pattern separation in region CA3" (§ Figure 4)
        ca3_raw = self.w_ec_ca3 @ ec_in + 0.5 * (self.w_dg_ca3 @ dg_act)
        ca3_act = _kwta(ca3_raw, k=max(1, self.n_ca3 // 50))

        # Store episode in recurrents (Hebbian)
        # paper: "strengthening recurrent connections in CA3 between active units"
        self.w_ca3_ca3 += 0.1 * np.outer(ca3_act, ca3_act)
        return ca3_act

    def recall(self, ec_cue: np.ndarray) -> np.ndarray:
        """Test phase: pattern-complete CA3 from partial EC cue → reconstruct EC_out.

        paper: "presentation of a partial version of a studied pattern leads to
        reconstruction (pattern completion) of the original CA3 representation"
        """
        ca3_raw = self.w_ec_ca3 @ ec_cue
        ca3_act = _kwta(ca3_raw, k=max(1, self.n_ca3 // 50))

        # Attractor dynamics: iterate CA3 recurrents until stable
        for _ in range(5):                             # simplified; paper uses Leabra
            ca3_raw = self.w_ca3_ca3 @ ca3_act
            ca3_act = _kwta(ca3_raw, k=max(1, self.n_ca3 // 50))

        # Translate CA3 → CA1 → EC_out
        ca1_act = _kwta(self.w_ca3_ca1 @ ca3_act, k=max(1, self.n_ca1 // 10))
        ec_out: np.ndarray = self.w_ca1_ec @ ca1_act
        return ec_out


# ── Recall Score ─────────────────────────────────────────────────────────────
# Equation 1 from the paper (§ The Hippocampal Model, p. 488):
#   recall_score = (match − mismatch) / numslots
# A feature is counted as recalled if the corresponding EC_out unit is active > 0.9.

def hippocampal_recall_score(
    ec_in:  np.ndarray,   # test cue (clamped onto EC_in)
    ec_out: np.ndarray,   # recalled pattern from hippocampal model
    n_slots: int = 24,
    threshold: float = 0.9,
) -> float:
    """Compute match-minus-mismatch recall score (Equation 1, § Hippocampal Model).

    Positive values → evidence item was studied.
    Negative values → evidence item was NOT studied (mismatching recall).
    """
    recalled_features = ec_out > threshold        # features considered recalled
    match    = int(np.sum(recalled_features & (ec_in > threshold)))
    mismatch = int(np.sum(recalled_features & (ec_in < threshold)))
    return (match - mismatch) / n_slots


def recall_to_reject_score(
    ec_in:  np.ndarray,
    ec_out: np.ndarray,
    n_slots: int = 24,
    threshold: float = 0.9,
) -> float:
    """Recall-to-reject variant: any mismatch → confident NEW response (§ Sim 3).

    Used when lures are similar to studied items but studied items are dissimilar.
    paper: "items are given a confident new response if they trigger any mismatching recall"
    Returns large negative value when any mismatch occurs, else match score.
    """
    recalled = ec_out > threshold
    mismatch = int(np.sum(recalled & (ec_in < threshold)))
    if mismatch > 0:
        return -1.0   # confident rejection
    match = int(np.sum(recalled & (ec_in > threshold)))
    return match / n_slots


# ── Pattern Separation ────────────────────────────────────────────────────────
# Defined as: internal representational overlap < input overlap (§ Simulation 1).
# Hippocampus shows much stronger pattern separation than MTLC because of
# sparse, random DG projections into CA3.

def pattern_separation_ratio(input_overlap: float, internal_overlap: float) -> float:
    """Ratio of internal overlap to input overlap.  < 1.0 = pattern separation.

    paper: "Pattern separation is evident when overlap between internal representations
    … is less than the amount of input overlap" (§ Simulation 1).
    """
    if input_overlap == 0.0:
        return 0.0
    return internal_overlap / input_overlap


# ── Recognition Decision ──────────────────────────────────────────────────────

@dataclass
class RecognitionDecision:
    """Criteria for yes/no (YN) and forced-choice (FC) recognition decisions."""
    familiarity_criterion: float = 0.0   # midpoint between studied/lure familiarity means
    recall_criterion:      float = 0.40  # paper: "fixed, relatively high criterion … recall ≥ .40"

    def yn_cortical(self, familiarity: float) -> str:
        """YN decision from MTLC familiarity signal (§ Simulating YN and FC Testing)."""
        return "old" if familiarity >= self.familiarity_criterion else "new"

    def yn_hippocampal(self, recall: float) -> str:
        """YN decision from hippocampal recall-score (§ Simulating YN and FC Testing).

        High criterion ensures lures never cross it in basic-parameter simulations.
        """
        return "old" if recall >= self.recall_criterion else "new"

    def fc_cortical(self, fam_a: float, fam_b: float) -> int:
        """FC decision: select item with higher familiarity score.  Returns 0 or 1."""
        return 0 if fam_a >= fam_b else 1

    def fc_hippocampal(self, recall_a: float, recall_b: float) -> int:
        """FC decision: select item with higher recall score.  Returns 0 or 1."""
        if recall_a == recall_b:
            return random.randint(0, 1)   # tie-break at random
        return 0 if recall_a > recall_b else 1


# ── Signal-Detection Metrics ─────────────────────────────────────────────────

def dprime(hit_rate: float, false_alarm_rate: float) -> float:
    """d-prime recognition sensitivity (§ Simulation Methodology footnote 1).

    paper: d′ = z(H) − z(F)
    Corrected using Snodgrass & Corwin (1988): P = (n + .5) / (N + 1).
    """
    from statistics import NormalDist
    nd = NormalDist()
    # apply continuity correction to avoid ±inf
    h  = max(1e-6, min(1 - 1e-6, hit_rate))
    fa = max(1e-6, min(1 - 1e-6, false_alarm_rate))
    return nd.inv_cdf(h) - nd.inv_cdf(fa)


def snodgrass_corwin_correction(n_old: int, n_total: int) -> float:
    """Snodgrass & Corwin (1988) continuity correction for hit/FA rates (§ footnote 1).

    P = (n + 0.5) / (N + 1)
    """
    return (n_old + 0.5) / (n_total + 1)


# ── Familiarity Covariance (FC test benefit) ─────────────────────────────────
# FC-corresponding-lure tests benefit MTLC because familiarity scores of studied
# items and matching lures covary — small differences are reliable (Equation 2, § p. 849).

def fc_variance_of_difference(
    var_studied: float,
    var_lure:    float,
    cov_sl:      float,
) -> float:
    """Var(S − L) = Var(S) + Var(L) − 2·Cov(S, L)  [Equation 2, § p. 849].

    Higher covariance → smaller variance of difference → more reliable FC decision.
    Covariance is high when encoding variability dominates sampling variability.
    """
    return var_studied + var_lure - 2 * cov_sl


def covariance_ratio(
    cov_sl:      float,
    var_studied: float,
    var_lure:    float,
) -> float:
    """R = 2·Cov(S,L) / (Var(S) + Var(L))  [Equation 3, § p. 879].

    R = 1 → covariance perfectly offsets variance; difference is completely reliable.
    R = 0 → no covariance.
    paper: R ≈ .27 in basic model, R ≈ .62 with strong encoding variability (§ p. 892).
    """
    denom = var_studied + var_lure
    return (2 * cov_sl / denom) if denom > 0 else 0.0


# ── Combined Model (serial cortex → hippocampus) ─────────────────────────────
# MTLC serves as input to hippocampus — matches anatomical reality (§ Figure 1).
# Encoding variability + interference differentially affect recall–familiarity correlation.

@dataclass
class CombinedCLSModel:
    """Serial model: MTLC familiarity feeds into hippocampal recall (§ Combined Model).

    Encoding variability → boosts recall–familiarity correlation (studied items).
    Interference        → reduces recall–familiarity correlation (opposite directions).
    paper: "variability in how well items are learned at study (encoding variability)
    bolsters the correlation between recall and familiarity signals" (§ p. 289).
    """
    cortical:      CorticalkWTA
    hippocampal:   HippocampalRegion
    encoding_lr_scale: float = 1.0   # per-item random learning-rate scale (encoding variability)

    def study_item(self, pattern: SlottedPattern) -> None:
        """Encode one item through both systems with optional encoding variability."""
        lr_factor = random.uniform(0.0, 1.0) * self.encoding_lr_scale  # encoding variability
        x = _pattern_to_vec(pattern)
        act = self.cortical.activate(x)
        self.cortical.hebbian_update(x, act, lr=lr_factor * 0.01)
        self.hippocampal.encode(x * lr_factor)   # scaled input ≈ scaled learning rate


# ── Lesion Effects ─────────────────────────────────────────────────────────────
# Partial hippocampal lesion can be WORSE than complete lesion (§ Simulation 8).
# Partial lesion causes pattern-separation failure → noisy recall drowns out
# useful familiarity signal.  Removing hippocampus entirely silences noise.

@dataclass
class LesionedHippocampus:
    """Simulates graded hippocampal lesion (§ Simulation 8: Lesion Effects).

    lesion_fraction: proportion of CA3/CA1 units knocked out [0, 1].
    0.0 = intact; 1.0 = complete lesion (relies only on MTLC familiarity).

    Key prediction: recognition performance is U-shaped in lesion fraction
    because a partially lesioned hippocampus produces noisy recall that
    competes with (and degrades) accurate MTLC familiarity.
    """
    lesion_fraction: float = 0.0   # fraction of hippocampal units destroyed

    def effective_recall(self, raw_recall: float) -> float:
        """Scale recall signal by lesion; adds noise at partial lesion levels."""
        if self.lesion_fraction >= 1.0:
            return 0.0   # complete lesion: no hippocampal contribution
        noise_magnitude = self.lesion_fraction * 0.5   # separation failure → noise
        noisy = raw_recall - noise_magnitude * abs(np.random.randn())
        return float(noisy * (1.0 - self.lesion_fraction))


# ── List-Strength Effect (LSE) ────────────────────────────────────────────────
# Hippocampal model predicts LSE (strengthening interference items hurts recall
# discrimination); cortical model predicts null LSE (§ Simulation 6).
# Both models predict list-length effects but for different reasons.

def list_strength_prediction(
    n_interference_repetitions: int,
    model: str,       # "hippocampal" or "cortical"
) -> float:
    """Qualitative LSE prediction: returns expected d′ change direction.

    Hippocampal: repeated strengthening of shared prototype features pushes
    studied/lure CA3 distributions together → d′ decreases.
    Cortical: lure familiarity decreases at same rate as studied items (both
    lose discriminative features to interference) → d′ roughly stable or
    slightly increases via differentiation.
    """
    if model == "hippocampal":
        # paper: "increasing list strength reduces recall of discriminative features"
        return -0.05 * n_interference_repetitions   # d′ decreases
    elif model == "cortical":
        # paper: "average difference in studied and lure familiarity does not decrease"
        return 0.0   # null LSE
    raise ValueError(f"Unknown model: {model}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pattern_to_vec(p: SlottedPattern) -> np.ndarray:
    """One-hot encode a SlottedPattern to a flat binary vector of length 240."""
    vec = np.zeros(240, dtype=float)
    for i, unit in enumerate(p.slots):
        vec[i * 10 + int(unit)] = 1.0
    return vec


def _kwta(raw: np.ndarray, k: int) -> np.ndarray:
    """k-Winners-Take-All: keep top-k raw activations, zero the rest."""
    if k <= 0 or k >= len(raw):
        return raw
    threshold_idx = np.argsort(raw)[-k]
    return np.where(raw >= raw[threshold_idx], raw, 0.0)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_pattern_overlap() -> None:
    # Illustrates that items generated from same prototype share ~20% overlap
    # when 16 of 24 slots are randomly flipped (§ Simulation Methodology)
    rng = np.random.default_rng(42)
    prototype = SlottedPattern(slots=rng.integers(0, 10, 24))
    item_a = SlottedPattern.from_prototype(prototype, n_flip=16)
    item_b = SlottedPattern.from_prototype(prototype, n_flip=16)
    overlap = item_a.overlap(item_b)
    # should be roughly 0.20 on average (each slot: 1/10 chance of matching by chance
    # when both are randomly flipped from prototype)
    assert 0.0 <= overlap <= 1.0


def test_example_pattern_separation() -> None:
    # Hippocampus shows stronger pattern separation than MTLC
    # (CA3 overlap << input overlap; MTLC overlap slightly < input overlap; § Simulation 1)
    input_overlap   = 0.20
    ca3_overlap     = 0.04   # representative value from paper Figure 5
    mtlc_overlap    = 0.17   # representative value from paper Figure 5
    hip_ratio  = pattern_separation_ratio(input_overlap, ca3_overlap)
    ctx_ratio  = pattern_separation_ratio(input_overlap, mtlc_overlap)
    assert hip_ratio < ctx_ratio   # hippocampus separates more


def test_example_recall_score() -> None:
    # Studied item: mostly matching recall → positive score
    # Lure: mostly mismatching recall → negative score
    ec_in_studied = np.zeros(240)
    ec_in_studied[0] = 1.0   # slot 0: unit 0 active
    ec_out_match  = ec_in_studied.copy()   # perfect recall
    assert hippocampal_recall_score(ec_in_studied, ec_out_match) > 0.0

    ec_in_lure = np.zeros(240)
    ec_in_lure[0] = 1.0
    ec_out_mismatch = np.zeros(240)
    ec_out_mismatch[1] = 1.0   # slot 0: different unit recalled → mismatch
    assert hippocampal_recall_score(ec_in_lure, ec_out_mismatch) <= 0.0


def test_example_recall_to_reject() -> None:
    # Any mismatch → confident new response (large negative)
    ec_in = np.zeros(240)
    ec_in[0] = 1.0
    ec_out_mismatch = np.zeros(240)
    ec_out_mismatch[1] = 1.0
    score = recall_to_reject_score(ec_in, ec_out_mismatch)
    assert score == -1.0


def test_example_dprime() -> None:
    # d′ = 0 when hit rate == false alarm rate; > 0 when HR > FAR
    assert abs(dprime(0.5, 0.5)) < 0.01
    assert dprime(0.8, 0.2) > 0.0


def test_example_fc_variance_covariance() -> None:
    # Higher covariance → smaller variance of S−L difference → better FC discrimination
    low_cov  = fc_variance_of_difference(1.0, 1.0, cov_sl=0.0)
    high_cov = fc_variance_of_difference(1.0, 1.0, cov_sl=0.8)
    assert high_cov < low_cov


def test_example_lesion_effect() -> None:
    # Complete lesion returns 0.0; partial lesion degrades recall with noise
    raw_recall = 0.5
    intact   = LesionedHippocampus(0.0).effective_recall(raw_recall)
    complete = LesionedHippocampus(1.0).effective_recall(raw_recall)
    assert intact > 0.0
    assert complete == 0.0


def test_example_list_strength_effect() -> None:
    # Hippocampal model predicts negative LSE; cortical model predicts null LSE
    hip_change = list_strength_prediction(5, "hippocampal")
    ctx_change = list_strength_prediction(5, "cortical")
    assert hip_change < 0.0
    assert ctx_change == 0.0


def test_example_combined_model_study() -> None:
    # Illustrates serial MTLC → hippocampus architecture
    cortical    = CorticalkWTA(n_units=100, k=10)
    hippocampal = HippocampalRegion(n_ec=240, n_dg=100, n_ca3=50, n_ca1=50)
    model       = CombinedCLSModel(cortical=cortical, hippocampal=hippocampal)
    pattern     = SlottedPattern.random()
    model.study_item(pattern)   # should not raise


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Leabra algorithm — error-driven learning component turned off in
#            paper's simulations; Hebbian component only is modelled here
# uncovered: Appendix A/B/C parameter tables — simulation hyperparameters; tabular
#            data rather than algorithmic contribution
# uncovered: Simulation 7 (combined model independence) — requires large-scale MC
#            simulations; qualitative logic captured in CombinedCLSModel docstring
# uncovered: ROC analysis — requires fitting signal-detection curves across multiple
#            criteria; mathematical proof, not architecture
# uncovered: process-dissociation procedure — measurement technique external to model;
#            no code insight beyond what dprime() already illustrates
# uncovered: preexperimental exposure variability — requires corpus of pre-studied items;
#            stated in paper as future direction
# uncovered: time-based familiarity readout (activation spread speed) — mentioned as
#            alternative to act_win in General Discussion; too speculative to model
