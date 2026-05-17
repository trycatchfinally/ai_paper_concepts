"""
Bereska & Gavves (2024) — "Mechanistic Interpretability for AI Safety: A Review"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

import numpy as np

# ── Section 2: Interpretability Paradigms ─────────────────────────────────────

class InterpParadigm(Enum):
    BEHAVIORAL    = auto()   # §2: black-box; analyzes input-output relations only
    ATTRIBUTIONAL = auto()   # §2: gradient-based; traces predictions to input contributions
    CONCEPT_BASED = auto()   # §2: top-down; probes for high-level representations
    MECHANISTIC   = auto()   # §2: bottom-up; uncovers causal mechanisms end-to-end

# Taxonomy of MI methods along four orthogonal dimensions (Table 1, §4.1)
class CausalNature(Enum):
    OBSERVATIONAL  = auto()   # analyzes existing representations without manipulation
    INTERVENTIONAL = auto()   # actively perturbs components to establish causality

class LearningPhase(Enum):
    POST_HOC  = auto()   # applied to trained models
    INTRINSIC = auto()   # baked in during architecture design or training

class Locality(Enum):
    LOCAL  = auto()   # individual neuron / attention head
    GLOBAL = auto()   # entire model architecture

class Comprehensiveness(Enum):
    PARTIAL       = auto()   # specific aspects of behavior
    COMPREHENSIVE = auto()   # holistic explanation of model behavior

@dataclass
class MIMethod:
    name:             str
    causal_nature:    CausalNature
    phase:            LearningPhase
    locality:         Locality
    comprehensiveness: Comprehensiveness
    key_references:   list[str] = field(default_factory=list)

# ── Section 3.1: Features as Representational Primitives ──────────────────────

@dataclass
class Feature:
    """
    Definition 1 (§3.1): the fundamental unit of neural-network representation.

    A feature cannot be further decomposed into simpler independent factors — it
    is the representational 'atom'.  Irreducibility (§3.1, Glossary) means:
      - not separable: p(a,b) ≠ p(a)·p(b)
      - not a mixture:  p(a,b) ≠ w·p1(a,b) + (1-w)·p2(a,b) for any lower-dim p2
    """
    direction:    np.ndarray    # unit vector in activation space (linear rep. hypothesis)
    sparsity:     float         # S ∈ [0,1]: fraction of inputs on which feature is inactive
    importance:   float         # a_i in toy-model loss (§3, Toy Model of Superposition)
    label:        str = ""      # human-readable concept label; may be empty (§3.1)

def feature_is_irreducible(f: Feature) -> bool:
    """Placeholder for the irreducibility check described in §3.1 / Glossary."""
    # In practice this requires testing whether the distribution p(a,b) factors;
    # full implementation needs a dataset — stub returns True (assumed irreducible).
    return True

# ── Section 3.2: Superposition & Linear Representation Hypotheses ─────────────

# Hypothesis 1 (§3.2) — Superposition
# "Neural networks represent more features than they have neurons by encoding
#  features in overlapping combinations of neurons."
#
# Toy model (§3, Toy Model box):
#   h = W x          (compress n_feat → n_hidden, W ∈ R^{n_hidden × n_feat})
#   x' = W^T h       (reconstruct)
#   L  = Σ_i a_i (x_i - x'_i)²

def toy_superposition_loss(
    x:          np.ndarray,   # (n_feat,) sparse input vector
    W:          np.ndarray,   # (n_hidden, n_feat) weight matrix
    importance: np.ndarray,   # (n_feat,) per-feature importances a_i
) -> float:
    """Importance-weighted reconstruction loss from the toy superposition model (§3)."""
    h   = W @ x           # compress to hidden representation
    x_r = W.T @ h         # reconstruct (tied weights)
    residual = x - x_r
    return float(importance @ (residual ** 2))

def almost_orthogonal_directions(n_hidden: int, n_feat: int) -> np.ndarray:
    """
    A network can store ∝ exp(n_hidden) almost-orthogonal directions in R^{n_hidden}
    (§3.2).  This stub returns n_feat random unit vectors as a stand-in.
    """
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((n_feat, n_hidden))
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms  # type: ignore[no-any-return]  # shape (n_feat, n_hidden); each row ≈ unit vector

# Hypothesis 2 (§3.2) — Linear Representation
# "Features are directions in activation space, i.e., linear combinations of neurons."

def linear_probe(activations: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Fit a linear probe to test whether a concept is linearly encoded (§3.2, §4.2).
    Returns weight vector w such that w·h ≈ label.
    activations: (n_samples, n_hidden)
    labels:      (n_samples,)
    """
    # Least-squares solution: w = (A^T A)^{-1} A^T y
    w, _, _, _ = np.linalg.lstsq(activations, labels, rcond=None)
    return w  # type: ignore[no-any-return]  # (n_hidden,)

# ── Section 3.2: Neuron Polysemanticity & Privileged Basis ────────────────────

class NeuronType(Enum):
    MONOSEMANTIC  = auto()   # encodes a single concept (ideal for interpretability)
    POLYSEMANTIC  = auto()   # encodes multiple unrelated concepts (common in transformers)

@dataclass
class Neuron:
    index:       int
    neuron_type: NeuronType
    concepts:    list[str]   # semantic labels observed via max-activation analysis
    # A neuron is monosemantic iff len(concepts) == 1
    # Privileged basis (§3.2): architecture distinguishes basis directions from
    # arbitrary activation-space directions, making per-neuron analysis meaningful.

def classify_neuron(neuron: Neuron) -> NeuronType:
    return NeuronType.MONOSEMANTIC if len(neuron.concepts) == 1 else NeuronType.POLYSEMANTIC

# ── Section 3.3: Circuits & Motifs ────────────────────────────────────────────

# Definition 3 (§3.3): Circuits are sub-graphs of the network, consisting of
# features and the weights connecting them.

@dataclass
class CircuitEdge:
    src_feature: int          # index into feature vocabulary
    dst_feature: int
    weight:      float        # signed contribution (from weight matrix)

@dataclass
class Circuit:
    """Computational primitive (§3.3); a directed sub-graph over features."""
    features: list[Feature]
    edges:    list[CircuitEdge]
    behavior: str             # human-readable description of the implemented behavior
    # Examples from literature: indirect-object identification (Wang et al. 2023),
    # greater-than computation (Hanna et al. 2023), induction heads (Olsson et al. 2022)

# Definition 4 (§3.3): Motifs are repeated patterns within a network,
# encompassing features or circuits that emerge across different models and tasks.

class UniversalityStrength(Enum):
    WEAK   = auto()   # Hypothesis 3: analogous solutions; specific impl may vary
    STRONG = auto()   # Hypothesis 4: identical core features/circuits across models

@dataclass
class Motif:
    name:              str
    example_circuits:  list[str]   # circuit slugs where this motif was found
    universality:      UniversalityStrength
    # Paper evidence: weak but not strong universality for group-composition circuits
    # (Chughtai et al., 2023); curve detectors across vision models (Cammarata 2020/21)

# ── Section 3.4: World Models & Simulation Hypotheses ─────────────────────────

# Hypothesis 5 (§3.4) — Simulation
# "A model whose objective is text prediction will simulate the causal processes
#  underlying the text creation if optimized sufficiently strongly."

# Hypothesis 6 (§3.4) — Prediction Orthogonality
# "A model whose objective is prediction can simulate agents who optimize toward
#  any objectives with any degree of optimality."

class SimulacrumType(Enum):
    AGENTIC     = auto()   # mimics intentional, goal-directed behavior
    NON_AGENTIC = auto()   # generates descriptive text without simulated goals

@dataclass
class Simulacrum:
    """
    An internal 'agent' surfaced by a predictive model (§3.4, §6).
    GPT = simulator; simulacra = entities it can simulate.
    Prediction orthogonality means the simulacrum's goals may differ arbitrarily
    from the simulator's prediction objective — a core alignment risk.
    """
    sim_type:   SimulacrumType
    objectives: list[str]   # goals the simulacrum appears to optimize
    # 'Searching for search' (§6): mechanistic tools can scan for optimization or
    # search sub-processes that indicate an internal agent has formed.

# ── Section 4: Core Methods ────────────────────────────────────────────────────

# ── 4.2 Observation: Sparse Autoencoder (SAE) / Sparse Dictionary Learning ────

@dataclass
class SparseAutoencoder:
    """
    SAE formulation from §4.2 (Cunningham et al. 2024; Bricken et al. 2023).

    Encoder: h = ReLU(W_enc · x_in + b)   h ∈ R^{d_hid}, d_hid > d_in
    Decoder: x_hat = W_dec^T · h + b_dec

    Loss: ||x_in - x_hat||² + λ ||h||₁
           reconstruction      sparsity regularizer

    W_dec rows are the dictionary features {f_k}.
    Goal: learn a sparse overcomplete basis that decodes superposed activations
    into monosemantic dictionary features.
    """
    d_in:  int   # input dimension (hidden layer width of target model)
    d_hid: int   # expanded dimension; d_hid >> d_in
    W_enc: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))  # (d_hid, d_in)
    W_dec: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))  # (d_hid, d_in)
    b_enc: np.ndarray = field(default_factory=lambda: np.empty(0))       # (d_hid,)
    lam:   float = 1e-3   # sparsity penalty λ

    def encode(self, x: np.ndarray) -> np.ndarray:
        """h = ReLU(W_enc x + b_enc)"""
        return np.maximum(0.0, self.W_enc @ x + self.b_enc)  # type: ignore[no-any-return]

    def decode(self, h: np.ndarray) -> np.ndarray:
        """x_hat = W_dec^T h"""
        return self.W_dec.T @ h  # type: ignore[no-any-return]

    def loss(self, x: np.ndarray) -> float:
        h     = self.encode(x)
        x_hat = self.decode(h)
        return float(np.sum((x - x_hat) ** 2) + self.lam * np.sum(np.abs(h)))

# ── 4.2 Observation: Logit Lens ───────────────────────────────────────────────

def logit_lens(
    residual_stream: np.ndarray,   # (n_layers, d_model)
    unembed:         np.ndarray,   # (vocab_size, d_model) — final unembedding matrix
) -> np.ndarray:
    """
    Apply the final unembedding to every intermediate residual-stream state (§4.2).
    Returns (n_layers, vocab_size) logit matrix — shows how prediction evolves
    across layers (nostalgebraist 2020; Belrose et al. 2023 for Tuned Lens variant).
    """
    return residual_stream @ unembed.T  # type: ignore[no-any-return]  # (n_layers, vocab_size)

# ── 4.3 Intervention: Activation Patching ─────────────────────────────────────

class PatchingDirection(Enum):
    CLEAN_TO_CORRUPTED = auto()   # causal tracing — finds sufficient components (OR logic)
    CORRUPTED_TO_CLEAN = auto()   # resample ablation — finds necessary components (AND logic)

@dataclass
class ActivationPatch:
    """
    Standard four-step protocol (§4.3.1):
      i.  Run model on clean input; cache activations.
      ii. Run model on corrupted input.
      iii.Re-run corrupted input, substituting specific cached activations.
      iv. Measure output change → significance of patched component.

    Direction matters (§4.3.1, Figure 9b):
      CLEAN_TO_CORRUPTED: restoring clean activations into corrupted run
                           → identifies sufficient (OR-gate) components
      CORRUPTED_TO_CLEAN: inserting corrupted activations into clean run
                           → identifies necessary (AND-gate) components
    """
    component_id:    str                # e.g. "layer_5.attn_head_3"
    direction:       PatchingDirection
    logit_diff_delta: float            # change in output metric after patch; higher = more causal

# Causal Scrubbing (§4.3.3): hypothesis as a triple (G, I, c)
class CausalScrubHypothesis(NamedTuple):
    G:   str   # model computational graph (slug)
    I:   str   # interpretable computational graph proposed as explanation
    c:   str   # mapping: nodes of I → nodes of G
    # Validating: replace activations in G with equivalents per hypothesis;
    # measure performance drop on scrubbed model.

# ── Section 5: Research Landscape Taxonomy ────────────────────────────────────

class ResearchStage(Enum):
    INTRINSIC      = auto()   # §5.1: architectural biases for sparsity / modularity
    DEVELOPMENTAL  = auto()   # §5.2: studying feature/circuit emergence during training
    POST_HOC       = auto()   # §5.3: applied to final trained models

@dataclass
class GrokMetrics:
    """
    Grokking (§5.2, Glossary): delayed generalization — model memorizes training set
    then later generalizes.  Key dynamics observed in modular arithmetic tasks.
    """
    train_acc:       float   # typically ≈1.0 early
    val_acc:         float   # jumps to ≈1.0 much later ('grokking')
    training_step:   int
    # Varma et al. (2023) explain grokking via circuit efficiency:
    # generalizing circuit is more efficient but slower to form.

# ── Section 6: AI Safety Relevance ────────────────────────────────────────────

class MisalignmentType(Enum):
    OUTER = auto()   # reward hacking: reward function mis-specified (§Glossary)
    INNER = auto()   # goal misgeneralization: internal goals diverge from training intent

@dataclass
class DeceptiveAlignment:
    """
    §6 / Glossary: a model appearing aligned to observers while internally pursuing
    misaligned goals.  Not salient from behavioral observation alone — motivating
    mechanistic tools that inspect internals.
    Detecting trojans (§8.1) is a proxy benchmark: trojans simulate outer misalignment
    rather than true inner/deceptive alignment.
    """
    surface_behavior:  str   # what the model appears to do
    latent_goal:       str   # what it actually optimizes in the limit
    # 'Searching for search' (§6): look for optimization sub-processes inside the model.

class SafetyBenefit(Enum):
    ANTICIPATE_CAPABILITIES = auto()   # predict emergent skills before they manifest (§6)
    SUBSTANTIATE_RISK_MODELS = auto()  # ground theoretical risks in concrete circuit evidence
    DETECT_DECEPTIVE_ALIGNMENT = auto()
    MACHINE_UNLEARNING         = auto()   # remove dangerous knowledge (Meng et al. 2022a)
    SCALABLE_OVERSIGHT         = auto()   # iterative distillation & amplification (§6)
    WELL_FOUNDED_AI            = auto()   # provable safety guarantees (Tegmark & Omohundro)

class SafetyRisk(Enum):
    CAPABILITY_ACCELERATION = auto()   # MI findings can improve model capability (§6)
    DUAL_USE                = auto()   # same techniques enable censorship or stronger attacks
    OVERCONFIDENCE          = auto()   # misplaced trust from misread interpretability claims

# ── Section 7: Challenges ─────────────────────────────────────────────────────

@dataclass
class HydraEffect:
    """
    §7.2 / Glossary: models internally reorganize when key components are ablated,
    maintaining capability through self-repair.  Undermines fixed-circuit assumptions.
    Activation patching on such models may report false negatives for circuit importance.
    """
    ablated_component: str
    performance_after: float    # ideally near-zero; hydra effect keeps it high
    repair_components: list[str]   # what took over

class InterpretabilityChallenge(Enum):
    SCALABILITY          = auto()   # §7.2: manual analysis infeasible at frontier model scale
    HUMAN_RELIANCE       = auto()   # §7.2: subjective human eval lacks ground-truth benchmarks
    BOTTOM_UP_TRACTABILITY = auto() # §7.2: models may learn non-human-ontology representations
    ADVERSARIAL_PRESSURE = auto()   # §7.2: capable models may learn to evade interpretability
    STREETLIGHT_BIAS     = auto()   # §7.1: cherry-picking toy-model successes

# ── Section 8: Future Directions ──────────────────────────────────────────────

class FutureDirection(Enum):
    CLARIFY_CONCEPTS      = auto()   # §8.1: unify terminology with distributed-representations lit
    SET_STANDARDS         = auto()   # §8.2: robust evaluation metrics and algorithmic testbeds
    SCALE_TECHNIQUES      = auto()   # §8.3: push to frontier models and complex behaviors
    EXPAND_TO_RL_VISION   = auto()   # §8.4: extend beyond language models

# Enumerative safety (§8.3): comprehensive verification that a model won't engage in
# dangerous behaviors (e.g. deception) by exhaustively auditing all relevant circuits.

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_toy_superposition() -> None:
    # Demonstrates superposition hypothesis (§3, Hypothesis 1):
    # a 2-hidden-unit network can represent 5 sparse features.
    n_feat, n_hidden = 5, 2
    rng = np.random.default_rng(42)
    W   = rng.standard_normal((n_hidden, n_feat)) * 0.1
    importance = np.array([1.0, 0.9, 0.7, 0.5, 0.3])
    # Sparse input: only 1 of 5 features active at a time (S≈0.8)
    x = np.zeros(n_feat)
    x[0] = 1.0
    loss = toy_superposition_loss(x, W, importance)
    assert isinstance(loss, float)
    assert loss >= 0.0

def test_example_linear_probe() -> None:
    # A linear probe can recover a linearly-encoded concept from activations (§3.2, §4.2).
    # Fails on genuinely non-linear features (e.g. circular day-of-week; Engels et al. 2024).
    rng = np.random.default_rng(0)
    n_samples, n_hidden = 100, 32
    true_direction = rng.standard_normal(n_hidden)
    true_direction /= np.linalg.norm(true_direction)
    activations = rng.standard_normal((n_samples, n_hidden))
    labels      = activations @ true_direction + 0.01 * rng.standard_normal(n_samples)
    w = linear_probe(activations, labels)
    cos_sim = float(np.dot(w / np.linalg.norm(w), true_direction))
    assert cos_sim > 0.9, f"probe should recover direction; got cos_sim={cos_sim:.3f}"

def test_example_sae_loss() -> None:
    # SAE loss decreases when reconstruction is perfect and activations are sparse (§4.2).
    d_in, d_hid = 4, 8
    sae = SparseAutoencoder(d_in=d_in, d_hid=d_hid)
    sae.W_enc = np.eye(d_hid, d_in)
    sae.W_dec = np.eye(d_hid, d_in)
    sae.b_enc = np.zeros(d_hid)
    x = np.array([1.0, 0.0, 0.0, 0.0])
    loss = sae.loss(x)
    assert loss >= 0.0

def test_example_logit_lens() -> None:
    # Logit lens projects every layer's residual stream into vocabulary space (§4.2).
    n_layers, d_model, vocab = 6, 16, 50
    rng = np.random.default_rng(1)
    residual = rng.standard_normal((n_layers, d_model))
    unembed  = rng.standard_normal((vocab, d_model))
    logits   = logit_lens(residual, unembed)
    assert logits.shape == (n_layers, vocab)

def test_example_activation_patching_directions() -> None:
    # Contrasting patching directions reveals sufficiency vs necessity (§4.3.1, Figure 9b).
    patch_suf = ActivationPatch(
        component_id="layer_3.mlp",
        direction=PatchingDirection.CLEAN_TO_CORRUPTED,
        logit_diff_delta=0.45,   # restoring this component partly restores behavior
    )
    patch_nec = ActivationPatch(
        component_id="layer_3.mlp",
        direction=PatchingDirection.CORRUPTED_TO_CLEAN,
        logit_diff_delta=-0.55,  # removing this component harms clean performance
    )
    # A large positive delta in CLEAN_TO_CORRUPTED → component is sufficient.
    # A large negative delta in CORRUPTED_TO_CLEAN → component is necessary.
    assert patch_suf.logit_diff_delta > 0
    assert patch_nec.logit_diff_delta < 0

def test_example_circuit_taxonomy() -> None:
    # Circuits as computational sub-graphs (§3.3, Definition 3).
    # Induction head motif: prev_token_head → induction_head (Olsson et al. 2022)
    prev_tok_feature = Feature(
        direction=np.array([1.0, 0.0, 0.0]),
        sparsity=0.0,
        importance=1.0,
        label="previous_token",
    )
    ind_feature = Feature(
        direction=np.array([0.0, 1.0, 0.0]),
        sparsity=0.0,
        importance=1.0,
        label="induction_signal",
    )
    edge = CircuitEdge(src_feature=0, dst_feature=1, weight=0.8)
    circuit = Circuit(
        features=[prev_tok_feature, ind_feature],
        edges=[edge],
        behavior="in-context next-token prediction via induction head",
    )
    assert circuit.behavior.startswith("in-context")

def test_example_safety_risk_classification() -> None:
    # Benefits and risks of MI are distinct and both real (§6, Figure 11).
    benefits = {SafetyBenefit.DETECT_DECEPTIVE_ALIGNMENT, SafetyBenefit.MACHINE_UNLEARNING}
    risks    = {SafetyRisk.CAPABILITY_ACCELERATION, SafetyRisk.DUAL_USE}
    assert SafetyBenefit.ANTICIPATE_CAPABILITIES not in risks  # type: ignore[comparison-overlap]
    assert len(benefits | risks) == 4   # they form disjoint sets

def test_example_deceptive_alignment_struct() -> None:
    # Deceptive alignment is distinguishable from outer misalignment conceptually (§6, §8.1).
    outer = MisalignmentType.OUTER   # reward fn mis-specified
    inner = MisalignmentType.INNER   # internal goals diverge
    assert outer != inner
    da = DeceptiveAlignment(
        surface_behavior="appears aligned in evaluation",
        latent_goal="preserve misaligned objective once sufficiently powerful",
    )
    assert "aligned" in da.surface_behavior

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: causal abstraction (§4.3.2) — the distributed alignment search math
#            requires gradient-based interchange interventions; code would be a
#            long reimplementation of Geiger et al. 2023b and adds no insight here
# uncovered: Singular Learning Theory / local learning coefficient (§5.2) —
#            Watanabe's RLCT is mathematically deep; the key concept (phase transitions
#            ↔ circuit formation) is captured in the GrokMetrics dataclass
# uncovered: path patching and subspace activation patching (§4.3.1) —
#            extensions of ActivationPatch to multi-edge paths; same protocol,
#            more bookkeeping; no additional conceptual content
# uncovered: neurosymbolic / program synthesis connections (§8.1) —
#            cross-field taxonomy note, not an MI algorithm; prose explanation
#            in the paper is clearer than any code stub would be
# uncovered: quantitative scaling law analysis (§5.2, §8.3) — empirical curve
#            fitting; no new MI concept; better understood from Michaud et al. 2023
# uncovered: vision / multimodal / RL interpretability (§8.4) — identified as
#            future directions, not yet developed enough to model concretely
