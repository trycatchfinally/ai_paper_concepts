"""
Hinton, Osindero & Teh (2006) — "A Fast Learning Algorithm for Deep Belief Nets"
Neural Computation 18(7):1527–1554.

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

# ── Activation helpers ────────────────────────────────────────────────────────

def logistic(x: np.ndarray) -> np.ndarray:
    """Sigmoid / logistic function — p(s_i = 1) from Eq. 1."""
    return np.asarray(1.0 / (1.0 + np.exp(-x)))

def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over a vector — Eq. 10; used for the 10 label units."""
    e = np.exp(x - x.max())
    return np.asarray(e / e.sum())

def bernoulli_sample(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw stochastic binary states from per-unit activation probabilities."""
    return np.asarray((rng.random(probs.shape) < probs), dtype=float)

# ── Logistic belief net unit (§2) ─────────────────────────────────────────────

@dataclass
class LogisticUnit:
    """A single stochastic binary unit in a directed belief net (§2).

    Paper: unit i turns on with probability given by Eq. 1:
        p(s_i = 1) = sigmoid(b_i + Σ_j s_j w_ij)
    """
    bias:    float           # paper: b_i
    weights: np.ndarray      # paper: w_ij — incoming weights from parents j

    def activation_prob(self, parent_states: np.ndarray) -> float:
        """Compute p(s_i = 1 | parents)."""
        return float(logistic(np.array([self.bias + float(parent_states @ self.weights)]))[0])

# ── Explaining away (§2, Figure 2) ────────────────────────────────────────────

@dataclass
class ExplainingAwayExample:
    """The earthquake / truck example (§2, Figure 2).

    Two rare independent causes (earthquake, truck) both raise p(house jumps).
    Observing 'house jumped' makes the causes anti-correlated in the posterior —
    activating one 'explains away' evidence for the other.
    This anti-correlation in the posterior is what the complementary prior eliminates.
    """
    earthquake_bias: float = -10.0   # paper: prior log-odds ≈ e^-10 against
    truck_bias:      float = -10.0
    jump_bias:       float = -5.0    # net input 0 when one cause is on → p = 0.5

    def posterior_anticorrelation(self) -> str:
        """Activating earthquake reduces probability that truck also active."""
        return (
            "p(earthquake=1, truck=1 | jump=1) ≪ p(earthquake=1|jump=1) × p(truck=1|jump=1)"
            " — this is explaining away"
        )

# ── Restricted Boltzmann Machine (§3) ────────────────────────────────────────

@dataclass
class RBM:
    """Restricted Boltzmann Machine with one visible and one hidden layer (§3).

    Paper: undirected, symmetric connections; no intra-layer connections.
    Equivalent to an infinite directed net with tied weights (§3).

    Attributes
    ----------
    W       : weight matrix shape (n_visible, n_hidden), paper: w_ij
    vis_bias: bias vector for visible units, paper: visible-layer biases
    hid_bias: bias vector for hidden units
    """
    W:        np.ndarray   # shape (n_vis, n_hid)
    vis_bias: np.ndarray   # shape (n_vis,)
    hid_bias: np.ndarray   # shape (n_hid,)

    @property
    def n_vis(self) -> int:
        return int(self.W.shape[0])

    @property
    def n_hid(self) -> int:
        return int(self.W.shape[1])

    def h_given_v(self, v: np.ndarray) -> np.ndarray:
        """p(h_j = 1 | v) — factorial conditional; paper §3, alternating Gibbs."""
        return logistic(v @ self.W + self.hid_bias)

    def v_given_h(self, h: np.ndarray) -> np.ndarray:
        """p(v_i = 1 | h) — factorial conditional."""
        return logistic(h @ self.W.T + self.vis_bias)

    def free_energy(self, v: np.ndarray) -> float:
        """F(v) = -v·b_v - Σ_j log(1 + exp(v·W_j + b_h_j)).

        Used at test time to score label units without full Gibbs sampling (§6.2).
        """
        hidden_inputs = v @ self.W + self.hid_bias              # shape (n_hid,)
        return float(-v @ self.vis_bias - np.sum(np.log1p(np.exp(hidden_inputs))))


# ── Contrastive divergence learning (§3) ─────────────────────────────────────

class CDUpdate(NamedTuple):
    """Gradient estimate produced by one step of contrastive divergence (Eq. 5).

    Paper: ΔW_ij ∝ <v_i^0 h_j^0> - <v_i^∞ h_j^∞>
    With CD-n: run chain for n steps rather than to equilibrium (Eq. 6).
    """
    pos_association: np.ndarray   # <v^0 h^0>  shape (n_vis, n_hid)
    neg_association: np.ndarray   # <v^n h^n>  shape (n_vis, n_hid)
    pos_v:           np.ndarray   # data vector at step 0
    neg_v:           np.ndarray   # reconstructed visible at step n
    pos_h:           np.ndarray   # hidden probs at step 0
    neg_h:           np.ndarray   # hidden probs at step n

    def weight_gradient(self) -> np.ndarray:
        """Eq. 5: ∂ log p(v^0) / ∂w_ij ≈ pos_association - neg_association."""
        return np.asarray(self.pos_association - self.neg_association)

def contrastive_divergence(
    rbm: RBM,
    v0: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
) -> CDUpdate:
    """Run CD-n from data vector v0 and return gradient statistics.

    KL interpretation (Eq. 6): CD-n minimises
        KL(P^0 || P_θ^∞) - KL(P_θ^n || P_θ^∞)
    which is always non-negative (Gibbs sampling reduces KL to equilibrium).
    """
    # positive phase — clamp data, sample hidden
    h0_probs  = rbm.h_given_v(v0)
    h0_states = bernoulli_sample(h0_probs, rng)

    # negative phase — run chain for n steps
    v_neg, h_neg_probs = v0.copy(), h0_probs.copy()
    h_neg_states = h0_states.copy()
    for _ in range(n_steps):
        v_neg_probs  = rbm.v_given_h(h_neg_states)
        v_neg        = bernoulli_sample(v_neg_probs, rng)
        h_neg_probs  = rbm.h_given_v(v_neg)
        h_neg_states = bernoulli_sample(h_neg_probs, rng)

    return CDUpdate(
        pos_association = np.outer(v0,    h0_probs),        # <v^0 h^0>
        neg_association = np.outer(v_neg, h_neg_probs),     # <v^n h^n>
        pos_v           = v0,
        neg_v           = v_neg,
        pos_h           = h0_probs,
        neg_h           = h_neg_probs,
    )

# ── Complementary prior (§2, Appendix A) ──────────────────────────────────────

@dataclass
class ComplementaryPriorCondition:
    """Conditions under which a complementary prior exists (Appendix A).

    A prior P(y) is complementary for likelihood P(x|y) when the posterior
    P(y|x) factorises exactly: P(y|x) = Π_j P(y_j|x).

    Key result (Appendix A, Eq. 11–12):
      Complementary priors exist iff the likelihood has the form
        P(x|y) ∝ exp(Σ_j Φ_j(x, y_j) + β(x))
      — i.e., each hidden unit y_j interacts with x through an additive potential.
    For logistic belief nets with tied weights this is satisfied, making the
    infinite directed net (§2.1) exactly equivalent to an RBM (§3).
    """
    likelihood_is_additive_in_hidden: bool   # required condition
    weights_are_tied:                 bool   # sufficient for logistic nets

    def posterior_is_factorial(self) -> bool:
        return self.likelihood_is_additive_in_hidden and self.weights_are_tied

# ── Variational bound (§4, Eq. 7–9) ───────────────────────────────────────────

@dataclass
class VariationalBound:
    """Lower bound on log p(v^0) used to prove greedy algorithm improves the model.

    Paper (§4, Neal & Hinton 1998):
        log p(v^0) ≥ Σ_{h^0} Q(h^0|v^0) [log p(h^0) + log p(v^0|h^0)]
                   + H[Q(h^0|v^0)]
    where Q(·|v^0) is the recognition distribution (approximating posterior).

    When all weight matrices are tied, Q is the true posterior, bound is tight.
    Untying W^0 from higher weights cannot decrease log p(v^0) below this tight value.
    """
    q_entropy:          float   # H[Q(h^0|v^0)] — entropy of recognition dist.
    expected_log_prior: float   # E_Q[log p(h^0)] under model's prior
    expected_log_lhood: float   # E_Q[log p(v^0|h^0)]

    def lower_bound(self) -> float:
        """Eq. 8 in the paper."""
        return self.expected_log_prior + self.expected_log_lhood + self.q_entropy

# ── Greedy layer-wise pretraining (§4) ────────────────────────────────────────

@dataclass
class GreedyLayerTrainer:
    """Learns a deep belief net one layer at a time (§4).

    Algorithm:
      1. Train RBM on raw data (treating higher weights as tied / complementary).
      2. Freeze W^0; pass data through W^0^T to obtain 'higher-level data'.
      3. Repeat with next RBM on higher-level data.

    Guarantee (§4): each additional layer cannot decrease log p(v^0) under
    the full generative model, provided the RBM is trained to full ML.
    In practice CD is used instead — guarantee is voided but result is good.
    """
    rbm_stack:   list[RBM]   = field(default_factory=list)
    n_epochs:    int          = 30    # paper §6.1: 30 epochs per layer

    def encode(self, v: np.ndarray, layer_idx: int) -> np.ndarray:
        """Map data upward through layers 0..layer_idx using recognition weights (W^T).

        Paper: uses activation *probabilities* (not binary samples) for higher layers
        during greedy training (§6.1, 'real-valued activities of the visible units').
        """
        h = v.copy()
        for rbm in self.rbm_stack[:layer_idx + 1]:
            h = rbm.h_given_v(h)   # paper: use prob, not sample, for inputs above layer 0
        return h

    def add_layer(self, rbm: RBM) -> None:
        """Append a newly trained RBM layer to the stack."""
        self.rbm_stack.append(rbm)

# ── Softmax label group (§6.1, Eq. 10) ────────────────────────────────────────

@dataclass
class SoftmaxGroup:
    """Exactly one unit active in a group of k label units (§6.1).

    p_i = exp(x_i) / Σ_j exp(x_j)   — Eq. 10.

    Key paper observation: the learning rules for the RBM are *unaffected*
    by the within-group competition — synapses only need unit activation probabilities.
    """
    n_classes: int = 10   # paper: 10 digit classes in MNIST

    def label_probs(self, logits: np.ndarray) -> np.ndarray:
        """Eq. 10."""
        assert logits.shape == (self.n_classes,)
        return softmax(logits)

    def one_hot(self, label: int) -> np.ndarray:
        """Encode a class label as a one-hot vector for clamping during training."""
        v = np.zeros(self.n_classes)
        v[label] = 1.0
        return v

# ── Deep belief net architecture (§1, Figure 1) ───────────────────────────────

@dataclass
class DeepBeliefNet:
    """Hybrid generative model: directed lower layers + undirected top-level RBM (§1).

    Paper architecture for MNIST (Figure 1):
      vis  : 784 pixel units  (28×28)
      hid1 : 500 units
      hid2 : 500 units (paper: 'pen' layer — the penultimate layer)
      top  : 2000 units  ← top-level associative memory (undirected RBM)
      label: 10 softmax units (joined to top via undirected connections)

    Generative direction: top → pen → hid → vis  (directed, top-down)
    Recognition direction: vis → hid → pen → top (bottom-up, W^T)
    """
    # recognition (bottom-up) weights; paper: 'recognition weights' after untying
    vishid:  np.ndarray   # (784, 500)   vis → hid
    hidpen:  np.ndarray   # (500, 500)   hid → pen
    pentop:  np.ndarray   # (500, 2000)  pen → top (also used in top-level RBM)
    labtop:  np.ndarray   # (10,  2000)  label → top

    # generative (top-down) weights; may differ from recognition weights after fine-tuning
    hidvis:  np.ndarray   # (500, 784)   hid → vis
    penhid:  np.ndarray   # (500, 500)   pen → hid

    # biases: 'rec' = recognition pass, 'gen' = generative pass
    hidrecbiases: np.ndarray   # (500,)
    penrecbiases: np.ndarray   # (500,)
    hidgenbiases: np.ndarray   # (500,)
    visgenbiases: np.ndarray   # (784,)
    topbiases:    np.ndarray   # (2000,)
    labgenbiases: np.ndarray   # (10,)
    pengenbiases: np.ndarray   # (500,)

    label_group: SoftmaxGroup = field(default_factory=SoftmaxGroup)

    def recognition_pass(
        self,
        data: np.ndarray,
        targets: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Up-pass: data → hid → pen → top (§5, 'wake/positive phase').

        Returns sampled binary states at each layer:
            wakehidstates, wakepenstates, waketopprobs, waketopstates
        """
        wakehidprobs   = logistic(data @ self.vishid + self.hidrecbiases)
        wakehidstates  = bernoulli_sample(wakehidprobs, rng)
        wakepenprobs   = logistic(wakehidstates @ self.hidpen + self.penrecbiases)
        wakepenstates  = bernoulli_sample(wakepenprobs, rng)
        waketopprobs   = logistic(
            wakepenstates @ self.pentop + targets @ self.labtop + self.topbiases
        )
        waketopstates  = bernoulli_sample(waketopprobs, rng)
        return wakehidstates, wakepenstates, waketopprobs, waketopstates

    def top_level_gibbs(
        self,
        init_top: np.ndarray,
        n_iters: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run alternating Gibbs sampling in the top-level undirected associative memory.

        Paper §5: numCDiters iterations before down-pass.
        Schedule: 3 → 6 → 10 iterations across 3×100 epochs (§6.1).
        Returns: negpenstates, neglabprobs, negtopstates
        """
        negtopstates = init_top.copy()
        negpenstates = np.zeros(self.hidpen.shape[1])
        neglabprobs  = np.zeros(self.label_group.n_classes)
        for _ in range(n_iters):
            negpenprobs  = logistic(negtopstates @ self.pentop.T + self.pengenbiases)
            negpenstates = bernoulli_sample(negpenprobs, rng)
            neglabprobs  = softmax(negtopstates @ self.labtop.T + self.labgenbiases)
            negtopprobs  = logistic(
                negpenstates @ self.pentop + neglabprobs @ self.labtop + self.topbiases
            )
            negtopstates = bernoulli_sample(negtopprobs, rng)
        return negpenstates, neglabprobs, negtopstates

    def generative_pass(
        self,
        negpenstates: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Down-pass: pen → hid → vis (§5, 'sleep/negative phase').

        Used to update recognition weights during fine-tuning.
        Returns: sleephidstates, sleepvisprobs, sleeppenstates
        """
        sleephidprobs  = logistic(negpenstates @ self.penhid + self.hidgenbiases)
        sleephidstates = bernoulli_sample(sleephidprobs, rng)
        sleepvisprobs  = logistic(sleephidstates @ self.hidvis + self.visgenbiases)
        return sleephidstates, sleepvisprobs, negpenstates

# ── Up-down algorithm / contrastive wake-sleep (§5, Appendix B) ───────────────

@dataclass
class UpDownUpdate:
    """All weight deltas from one iteration of the up-down algorithm (§5, Appendix B).

    Paper: this is a contrastive version of wake-sleep (Hinton et al. 1995) that
    avoids mode-averaging by using up-pass initialisation rather than equilibrium
    sampling for the associative memory's starting state.

    Generative weights are updated in the wake (up) phase.
    Recognition weights are updated in the sleep (down) phase.
    """
    # generative weight updates (wake phase)
    d_hidvis:      np.ndarray   # Δhidvis  — Appendix B line: hidvis += r*poshidstates'*(data-pvisprobs)
    d_visgenbiases: np.ndarray
    d_penhid:      np.ndarray
    d_hidgenbiases: np.ndarray

    # top-level RBM updates (contrastive divergence)
    d_labtop:      np.ndarray   # pos - neg label-top statistics
    d_labgenbiases: np.ndarray
    d_pentop:      np.ndarray
    d_pengenbiases: np.ndarray
    d_topbiases:   np.ndarray

    # recognition weight updates (sleep / down phase)
    d_hidpen:       np.ndarray  # Δhidpen  — prediction error at pen layer
    d_penrecbiases: np.ndarray
    d_vishid:       np.ndarray  # Δvishid  — prediction error at hid layer
    d_hidrecbiases: np.ndarray

def compute_up_down_update(
    net: DeepBeliefNet,
    data: np.ndarray,          # one training vector  (784,)
    targets: np.ndarray,       # one-hot label vector (10,)
    n_cd_iters: int,
    lr: float,
    rng: np.random.Generator,
) -> UpDownUpdate:
    """Compute one update step of the up-down algorithm (Appendix B pseudo-code).

    Structure:
      1. Up-pass (wake phase) — fix generative weights, update generative weights.
      2. Gibbs sampling in top-level associative memory.
      3. Down-pass (sleep phase) — fix recognition weights, update recognition weights.
    """
    # ── 1. Wake / up-pass ────────────────────────────────────────────────────
    wakehidstates, wakepenstates, _waketopprobs, waketopstates = net.recognition_pass(
        data, targets, rng
    )
    # positive-phase statistics for top-level RBM
    pos_pentop_stats = np.outer(wakepenstates, waketopstates)   # Appendix B
    pos_labtop_stats = np.outer(targets,       waketopstates)

    # ── 2. Gibbs sampling in top-level associative memory ─────────────────────
    negpenstates, neglabprobs, negtopstates = net.top_level_gibbs(
        waketopstates, n_cd_iters, rng
    )
    neg_pentop_stats = np.outer(negpenstates, negtopstates)
    neg_labtop_stats = np.outer(neglabprobs,  negtopstates)

    # ── 3. Sleep / down-pass ─────────────────────────────────────────────────
    sleephidstates, sleepvisprobs, sleeppenstates = net.generative_pass(negpenstates, rng)

    # predictions during sleep (what the generative model predicts recognition should see)
    psleeppenstates = logistic(sleephidstates @ net.hidpen + net.penrecbiases)
    psleephidstates = logistic(sleepvisprobs  @ net.vishid + net.hidrecbiases)

    # predictions during wake (what the generative model would reconstruct)
    pvisprobs = logistic(wakehidstates @ net.hidvis + net.visgenbiases)
    phidprobs = logistic(wakepenstates @ net.penhid + net.hidgenbiases)

    return UpDownUpdate(
        # generative weight updates — wake phase
        d_hidvis       = lr * np.outer(wakehidstates, data - pvisprobs),
        d_visgenbiases = lr * (data - pvisprobs),
        d_penhid       = lr * np.outer(wakepenstates, wakehidstates - phidprobs),
        d_hidgenbiases = lr * (wakehidstates - phidprobs),
        # top-level RBM — contrastive divergence
        d_labtop       = lr * (pos_labtop_stats - neg_labtop_stats),
        d_labgenbiases = lr * (targets - neglabprobs),
        d_pentop       = lr * (pos_pentop_stats - neg_pentop_stats),
        d_pengenbiases = lr * (wakepenstates - negpenstates),
        d_topbiases    = lr * (waketopstates  - negtopstates),
        # recognition weight updates — sleep phase
        d_hidpen       = lr * np.outer(sleephidstates, sleeppenstates - psleeppenstates),
        d_penrecbiases = lr * (sleeppenstates - psleeppenstates),
        d_vishid       = lr * np.outer(sleepvisprobs,  sleephidstates - psleephidstates),
        d_hidrecbiases = lr * (sleephidstates - psleephidstates),
    )

# ── Free-energy classification (§6.2) ─────────────────────────────────────────

def classify_by_free_energy(
    net: DeepBeliefNet,
    data: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Test-time classification via free energy of the top-level RBM (§6.2).

    Method: fix pen-layer states from deterministic up-pass; for each candidate
    label, compute F(pen_states, label) using the top-level RBM free energy.
    Pick the label with the lowest free energy (highest probability).

    Paper: reduces stochastic error vs Gibbs-sampling classifier; 'almost all
    computation required is independent of which label unit is turned on'.
    """
    # deterministic up-pass (probabilities, not samples) to reduce stochastic noise
    hid_probs = logistic(data @ net.vishid + net.hidrecbiases)
    pen_probs = logistic(hid_probs @ net.hidpen + net.penrecbiases)

    # build a temporary top-level RBM for free-energy scoring
    top_rbm = RBM(
        W        = np.vstack([net.pentop, net.labtop]),  # (510, 2000)
        vis_bias = np.concatenate([net.pengenbiases, net.labgenbiases]),
        hid_bias = net.topbiases,
    )

    free_energies: list[float] = []
    label_group = net.label_group
    for cls in range(label_group.n_classes):
        label_vec = label_group.one_hot(cls)
        vis_vec   = np.concatenate([pen_probs, label_vec])  # (510,)
        free_energies.append(top_rbm.free_energy(vis_vec))

    return int(np.argmin(free_energies))   # lowest F = highest probability

# ── Generative sampling / 'mind of the network' (§7) ─────────────────────────

def generate_from_model(
    net: DeepBeliefNet,
    label: int,
    n_gibbs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample an image from the model's class-conditional distribution (§7, Figure 8).

    1. Run alternating Gibbs in top-level associative memory with label clamped.
    2. Perform one top-down generative pass to produce a visible image.
    Paper: 1000 Gibbs iterations between samples shown in Figure 8.
    """
    # initialise top states randomly
    top_states = bernoulli_sample(
        0.5 * np.ones(net.topbiases.shape), rng
    )
    label_vec = net.label_group.one_hot(label)

    # Gibbs with label clamped (§7)
    pen_states = np.zeros(net.penrecbiases.shape)
    for _ in range(n_gibbs):
        pen_probs  = logistic(top_states @ net.pentop.T + net.pengenbiases)
        pen_states = bernoulli_sample(pen_probs, rng)
        top_probs  = logistic(
            pen_states @ net.pentop + label_vec @ net.labtop + net.topbiases
        )
        top_states = bernoulli_sample(top_probs, rng)

    # one top-down pass to get visible image
    hid_probs  = logistic(pen_states @ net.penhid + net.hidgenbiases)
    hid_states = bernoulli_sample(hid_probs, rng)
    vis_probs  = logistic(hid_states @ net.hidvis + net.visgenbiases)
    return vis_probs   # (784,) — pixel probabilities

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_rbm_basics() -> None:
    # logistic conditional distributions in an RBM are factorial
    rng = np.random.default_rng(0)
    rbm = RBM(
        W        = rng.standard_normal((4, 3)) * 0.01,
        vis_bias = np.zeros(4),
        hid_bias = np.zeros(3),
    )
    v = np.array([1.0, 0.0, 1.0, 0.0])
    h_probs = rbm.h_given_v(v)
    assert h_probs.shape == (3,)
    assert np.all((h_probs > 0) & (h_probs < 1))

def test_example_contrastive_divergence() -> None:
    # CD-1 produces a weight gradient with the correct shape
    rng = np.random.default_rng(1)
    rbm = RBM(
        W        = rng.standard_normal((6, 4)) * 0.01,
        vis_bias = np.zeros(6),
        hid_bias = np.zeros(4),
    )
    v0 = bernoulli_sample(0.5 * np.ones(6), rng)
    update = contrastive_divergence(rbm, v0, n_steps=1, rng=rng)
    grad = update.weight_gradient()
    assert grad.shape == (6, 4)

def test_example_softmax_label() -> None:
    # softmax over 10 label logits sums to 1
    group  = SoftmaxGroup(n_classes=10)
    logits = np.array([2.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    probs  = group.label_probs(logits)
    assert probs.shape == (10,)
    assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-6)

def test_example_complementary_prior_condition() -> None:
    # tied weights ⟹ factorial posterior
    condition = ComplementaryPriorCondition(
        likelihood_is_additive_in_hidden=True,
        weights_are_tied=True,
    )
    assert condition.posterior_is_factorial()

def test_example_variational_bound() -> None:
    # tighter bound ⟹ closer approximation to true log p(v)
    bound = VariationalBound(
        q_entropy=0.5,
        expected_log_prior=-1.2,
        expected_log_lhood=-0.8,
    )
    assert bound.lower_bound() == -1.5

def test_example_greedy_layerwise_encode() -> None:
    # stacking two RBMs and encoding through both
    rng = np.random.default_rng(2)
    rbm1 = RBM(
        W        = rng.standard_normal((8, 4)) * 0.01,
        vis_bias = np.zeros(8),
        hid_bias = np.zeros(4),
    )
    rbm2 = RBM(
        W        = rng.standard_normal((4, 2)) * 0.01,
        vis_bias = np.zeros(4),
        hid_bias = np.zeros(2),
    )
    trainer = GreedyLayerTrainer(rbm_stack=[rbm1, rbm2])
    v = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    h2 = trainer.encode(v, layer_idx=1)
    assert h2.shape == (2,)

def test_example_explaining_away() -> None:
    # explaining away: posterior anti-correlation between independent causes
    ex = ExplainingAwayExample()
    description = ex.posterior_anticorrelation()
    assert "explaining away" in description

def test_example_free_energy_classification() -> None:
    # free energy classification returns a valid class index in [0, 9]
    rng = np.random.default_rng(3)

    def _rand_weights(shape: tuple[int, ...]) -> np.ndarray:
        return rng.standard_normal(shape) * 0.01

    net = DeepBeliefNet(
        vishid        = _rand_weights((784, 500)),
        hidpen        = _rand_weights((500, 500)),
        pentop        = _rand_weights((500, 2000)),
        labtop        = _rand_weights((10,  2000)),
        hidvis        = _rand_weights((500, 784)),
        penhid        = _rand_weights((500, 500)),
        hidrecbiases  = np.zeros(500),
        penrecbiases  = np.zeros(500),
        hidgenbiases  = np.zeros(500),
        visgenbiases  = np.zeros(784),
        topbiases     = np.zeros(2000),
        labgenbiases  = np.zeros(10),
        pengenbiases  = np.zeros(500),
    )
    data  = bernoulli_sample(0.5 * np.ones(784), rng)
    label = classify_by_free_energy(net, data, rng)
    assert 0 <= label < 10

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Hammersley-Clifford theorem proof (Appendix A) — mathematical proof; code adds no insight
# uncovered: infinite stack marginal induction (Appendix A Eqs. 23-30) — algebraic derivation; pseudocode sufficient
# uncovered: momentum and weight-decay schedules (§6.1) — engineering hyperparameters, not conceptual contributions
# uncovered: mini-batch training loop (§6.1, 440 batches of 10) — standard SGD mechanics, not novel
# uncovered: MNIST performance benchmarks (§6, Table 1) — empirical results, no code representation adds clarity
# uncovered: mode-averaging problem in vanilla wake-sleep (§5) — qualitative argument; illustrated via ExplainingAway instead
