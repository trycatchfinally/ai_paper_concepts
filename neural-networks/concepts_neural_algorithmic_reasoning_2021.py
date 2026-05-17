"""
Veličković & Blundell (2021) — "Neural Algorithmic Reasoning"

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


# ── Core thesis: algorithms vs. deep learning ─────────────────────────────────
# The paper argues algorithms and deep learning have complementary properties:
#   Algorithms: strong precondition/postcondition guarantees, complexity bounds,
#               operate on abstract inputs, inflexible to real-world variation
#   Deep learning: flexible, data-driven, no formal guarantees, handles raw input
# The goal: combine both — let NNs mimic algorithmic computation in latent space.

@dataclass(frozen=True)
class AlgorithmProperties:
    """Formal properties algorithms possess that NNs lack. (§intro)"""
    precondition:   str   # what the algorithm assumes about its inputs
    postcondition:  str   # what the algorithm guarantees about its outputs
    time_complexity: str  # e.g. "O(n log n)"
    space_complexity: str


@dataclass(frozen=True)
class DeepLearningProperties:
    """Properties of deep learning that complement algorithms. (§intro)"""
    handles_raw_input:   bool  # no manual feature extraction required
    has_formal_guarantee: bool  # False — neural nets lack formal correctness guarantees
    can_adapt_to_data:   bool  # True — learned parameters adapt to domain
    generalises_by:      str   # "interpolation within training distribution"


ALGORITHM_VS_DL = (
    AlgorithmProperties(
        precondition    = "finite list of integers in mutable memory",
        postcondition   = "same integers in non-decreasing order",
        time_complexity = "O(n log n)",
        space_complexity = "O(1)",
    ),
    DeepLearningProperties(
        handles_raw_input    = True,
        has_formal_guarantee = False,
        can_adapt_to_data    = True,
        generalises_by       = "interpolation within training distribution",
    ),
)


# ── The algorithmic bottleneck ─────────────────────────────────────────────────
# §core argument: applying algorithms to real-world data requires manual conversion
# from raw input x (e.g. noisy traffic data) to abstract input x̄ (e.g. edge weights).
# This conversion:
#   (1) loses information — complex real-world signals → scalar summaries
#   (2) may be infeasible — needed data may be latent or unobservable
#   (3) propagates errors — downstream algorithm treats scalars as ground truth
# The "algorithmic bottleneck" = this information loss at the raw→abstract boundary.
# Historical example: Harris & Ross (1955) railway flow network study — real traffic
# complexity compressed to single scalar capacities per edge.

@dataclass
class AlgorithmicBottleneck:
    """Information loss from raw→abstract conversion. (§bottleneck section)"""
    raw_input_dim:       int    # dimensionality of real-world input x
    abstract_input_dim:  int    # dimensionality of algorithmic input x̄ (much smaller)
    info_loss_fraction:  float  # estimated fraction of raw signal discarded
    manual_conversion:   bool   # True → requires human feature engineering


def demonstrate_bottleneck(
    raw_x: np.ndarray,            # e.g. traffic sensor readings (high-dim)
    manual_encoder: np.ndarray,   # hand-crafted projection to scalar edge weights
) -> np.ndarray:
    """Illustrate scalar compression from raw to abstract input. (§bottleneck)"""
    # The algorithm only sees the scalars; all other structure in raw_x is lost.
    # This is the source of the bottleneck: the algorithm commits to these values.
    return manual_encoder @ raw_x  # type: ignore[no-any-return]  # shape: (abstract_dim,) from (raw_dim,)


# ── The NAR blueprint: encode-process-decode ──────────────────────────────────
# §blueprint: given algorithm A that operates on abstract inputs x̄, the procedure is:
#
# Step 1 — Train algorithmic reasoner:
#   Learn f, P, g such that g(P(f(x̄))) ≈ A(x̄)
#   f = encoder: abstract input → latent space of P
#   P = processor: executes algorithm in latent space (the key learned component)
#   g = decoder: latent → abstract output
#
# Step 2 — Set up raw encoder/decoder:
#   f̃ maps raw input x to P's input latent space
#   g̃ maps P's output latent space to desired real-world output
#
# Step 3 — Swap and freeze:
#   Fix P's weights; learn f̃ and g̃ by gradient descent on real-world loss.
#   P acts as a frozen algorithmic backbone; f̃/g̃ adapt it to the domain.

@dataclass
class NARBlueprint:
    """
    The encode-process-decode pipeline. (§blueprint)

    Phase 1: train on abstract (synthetic) inputs.
    Phase 2: freeze P, swap encoders for raw-data versions.
    """
    # Phase 1 (trained on abstract inputs x̄):
    encoder_abstract_dim: int    # input dim of f — abstract feature size
    processor_latent_dim: int    # latent space dim where P operates
    decoder_output_dim:   int    # output dim of g — abstract output size
    # Phase 2 (frozen P; new raw-data wrappers):
    raw_input_dim:        int    # input dim of f̃ — raw real-world input
    raw_output_dim:       int    # output dim of g̃ — real-world desired output


def encoder_abstract(
    x_bar: np.ndarray,  # abstract algorithmic input, shape (abstract_dim,)
    W_f:   np.ndarray,  # encoder weight matrix (latent_dim, abstract_dim); paper: f
) -> np.ndarray:
    """Step 1: encode abstract input into processor latent space. (§blueprint)"""
    return np.tanh(W_f @ x_bar)  # type: ignore[no-any-return]  # shape (latent_dim,)


def processor(
    h: np.ndarray,      # latent representation, shape (latent_dim,)
    W_p: np.ndarray,    # processor weights; paper: P — trained to execute algorithm A
) -> np.ndarray:
    """
    The core learned component: executes algorithm A in latent space. (§blueprint)

    P is trained on abstract inputs; after training its weights are FROZEN.
    'We find a combinatorial algorithm that operates by matrix multiplications,
    hence natively admits useful gradients.' (§blueprint)
    """
    return np.tanh(W_p @ h)  # type: ignore[no-any-return]  # one-step approximation; real P is multi-step


def decoder_abstract(
    h_out: np.ndarray,  # output latent from P, shape (latent_dim,)
    W_g:   np.ndarray,  # decoder weight matrix (abstract_output_dim, latent_dim)
) -> np.ndarray:
    """Step 1: decode processor output back to abstract space. (§blueprint)"""
    return W_g @ h_out  # type: ignore[no-any-return]  # shape (abstract_output_dim,)


def encoder_raw(
    x: np.ndarray,      # raw real-world input, shape (raw_input_dim,)
    W_f_tilde: np.ndarray,  # raw encoder weights (latent_dim, raw_input_dim); paper: f̃
) -> np.ndarray:
    """
    Step 2/3: raw-data encoder learned to map raw input into P's latent space. (§blueprint)

    Replaces the human feature engineer. Parameters trained by backprop through g̃ and P.
    'The raw encoder function f̃ has the potential to replace the human feature engineer.'
    """
    return np.tanh(W_f_tilde @ x)  # type: ignore[no-any-return]  # shape (latent_dim,)


def decoder_raw(
    h_out: np.ndarray,       # output latent from frozen P
    W_g_tilde: np.ndarray,   # raw decoder weights (raw_output_dim, latent_dim); paper: g̃
) -> np.ndarray:
    """Step 2/3: decode processor output to real-world target output. (§blueprint)"""
    return W_g_tilde @ h_out  # type: ignore[no-any-return]  # shape (raw_output_dim,)


# ── Three desirable properties of the processor P ────────────────────────────
# §blueprint: P is useful because it:
#   (a) aligned with computations of the target algorithm (supervision on intermediate steps)
#   (b) operates by matrix multiplications → admits gradients; can be fine-tuned
#   (c) operates over high-dimensional latent spaces → not vulnerable to bottleneck;
#       richer representation than scalar edge weights

@dataclass(frozen=True)
class ProcessorProperty:
    label:       str   # (a), (b), (c)
    description: str
    contrast:    str   # what the classical algorithm lacks here


PROCESSOR_PROPERTIES = [
    ProcessorProperty(
        label       = "(a)",
        description = "aligned with algorithm internals via supervision on intermediate steps",
        contrast    = "classical algorithm produces output only; no gradient-friendly form",
    ),
    ProcessorProperty(
        label       = "(b)",
        description = "operates by matrix multiplications — natively admits useful gradients",
        contrast    = "classical algorithm uses branches, comparisons; not differentiable",
    ),
    ProcessorProperty(
        label       = "(c)",
        description = "operates over high-dimensional latent space — resistant to bottleneck",
        contrast    = "classical algorithm commits to scalar abstractions; information loss",
    ),
]


# ── The abstract vs. raw input distinction ───────────────────────────────────
# §bottleneck: x̄ = abstract input (what the algorithm expects; e.g., edge weights)
#             x  = raw input    (what is actually observed; e.g., sensor readings)
# NAR trains P on x̄ (synthetically generated), then adapts to x via f̃/g̃.
# This separation means P learns pure algorithmic computation, not domain specifics.

class InputPair(NamedTuple):
    raw:      np.ndarray   # x — real-world observation
    abstract: np.ndarray   # x̄ — abstract algorithmic input (may be latent/unobservable)


def synthesize_abstract_input(dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate synthetic abstract inputs for Phase 1 training. (§blueprint Step 1)
    Because x̄ is abstract (e.g., graph edge weights), synthetic generation is easy.
    Phase 2 replaces this with raw data — but P is already trained by then.
    """
    return rng.uniform(0.0, 1.0, size=(dim,))


# ── Value Iteration and XLVIN: a worked example ───────────────────────────────
# §RL example: Value Iteration (VI) is an exact RL algorithm — it computes optimal
# value function V* given full knowledge of transition probabilities P(s'|s,a)
# and reward R(s,a). These are usually hidden in real environments.
#
# XLVIN (Zhu et al.) instantiates the NAR blueprint for VI:
#   f  = encodes graph-structured abstract environment (known transition graph)
#   P  = learned VI executor (GNN computing Bellman backups in latent space)
#   g  = decodes value estimates
#   f̃  = encodes raw pixel observations → P's latent space
#   g̃  = decodes to value or policy output
# P is trained with VI supervision on synthetic known environments,
# then frozen while f̃/g̃ adapt to partial-obs pixel inputs.

@dataclass
class ValueIterationConfig:
    """Parameters for the VI algorithm and its XLVIN neural instantiation. (§RL)"""
    num_states:    int    # |S| — number of states in abstract MDP
    num_actions:   int    # |A| — number of actions
    gamma:         float  # discount factor ∈ [0, 1)
    latent_dim:    int    # dimension of P's internal latent space


def bellman_backup(
    V:     np.ndarray,   # current value estimates, shape (num_states,)
    R:     np.ndarray,   # reward matrix, shape (num_states, num_actions)
    T:     np.ndarray,   # transition tensor, shape (num_states, num_actions, num_states)
    gamma: float,
) -> np.ndarray:
    """
    One step of Value Iteration: V_{t+1}(s) = max_a Σ T(s,a,s')[R(s,a) + γ V_t(s')].
    This is what the NAR processor P is trained to mimic in latent space. (§RL example)
    """
    q_values = R + gamma * (T @ V)   # T@V: Σ_{s'} T(s,a,s') V(s') → shape (s,a)
    return q_values.max(axis=1)  # type: ignore[no-any-return]  # shape (num_states,)


@dataclass
class XLVINBottleneckComparison:
    """
    XLVIN vs. ATreeC: illustration of why the bottleneck matters. (§RL example)

    ATreeC applies VI directly on raw-predicted scalars (hits the bottleneck).
    XLVIN runs VI in the latent space of P (avoids the bottleneck).
    """
    method:              str    # "xlvin" or "atreec"
    applies_vi_to:       str    # "latent representations" | "predicted scalars"
    hits_bottleneck:     bool   # True → predicting scalars from raw data is lossy
    low_data_advantage:  bool   # XLVIN performs better in low-data regimes


XLVIN_VS_ATREEC = [
    XLVINBottleneckComparison(
        method             = "xlvin",
        applies_vi_to      = "latent representations",
        hits_bottleneck    = False,
        low_data_advantage = True,
    ),
    XLVINBottleneckComparison(
        method             = "atreec",
        applies_vi_to      = "predicted scalars",
        hits_bottleneck    = True,
        low_data_advantage = False,
    ),
]


# ── Generalization argument ────────────────────────────────────────────────────
# §conclusion: NAR enables algorithms to generalize beyond their designed preconditions.
# A classical sorting algorithm has preconditions like "finite list of comparable items".
# A neural algorithmicly-trained reasoner, once adapted via f̃/g̃ to images (say),
# can sort items by visual similarity — a precondition the original algorithm never had.
# "Neural algorithmic reasoning will allow for applying classical algorithms on inputs
# that substantially generalise the preconditions specified by their designers." (§conclusion)

@dataclass(frozen=True)
class GeneralizationGap:
    """Difference between what algorithm requires vs. what NAR can handle. (§conclusion)"""
    algorithm:           str
    classical_precond:   str   # what the classical algorithm requires
    nar_extended_input:  str   # what NAR can handle after Phase 2 adaptation


GENERALISATION_EXAMPLES = [
    GeneralizationGap(
        algorithm          = "shortest_path",
        classical_precond  = "edge weights are real-valued scalars",
        nar_extended_input = "raw sensor readings, images, or text descriptions of edges",
    ),
    GeneralizationGap(
        algorithm          = "value_iteration",
        classical_precond  = "known transition probabilities P(s'|s,a) and rewards R",
        nar_extended_input = "partial-observation pixel inputs from environment rollouts",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_bottleneck_information_loss() -> None:
    # §bottleneck: compressing high-dim raw input to low-dim scalar abstractions
    rng = np.random.default_rng(0)
    raw_dim = 128      # e.g. sensor readings
    abstract_dim = 4   # e.g. four edge capacities in a flow network
    manual_encoder = rng.standard_normal((abstract_dim, raw_dim))
    raw_x = rng.standard_normal(raw_dim)
    abstract_x = demonstrate_bottleneck(raw_x, manual_encoder)
    assert abstract_x.shape == (abstract_dim,)
    # 124 dimensions of information were discarded — the bottleneck
    assert raw_dim - abstract_dim == 124


def test_example_encode_process_decode_phase1() -> None:
    # §blueprint Step 1: abstract input → latent → abstract output
    rng = np.random.default_rng(1)
    abstract_dim, latent_dim, output_dim = 4, 16, 4
    W_f = rng.standard_normal((latent_dim, abstract_dim))
    W_p = rng.standard_normal((latent_dim, latent_dim))
    W_g = rng.standard_normal((output_dim, latent_dim))
    x_bar = synthesize_abstract_input(abstract_dim, rng)
    h   = encoder_abstract(x_bar, W_f)
    h_p = processor(h, W_p)
    y   = decoder_abstract(h_p, W_g)
    assert h.shape   == (latent_dim,)
    assert h_p.shape == (latent_dim,)
    assert y.shape   == (output_dim,)


def test_example_encode_process_decode_phase2() -> None:
    # §blueprint Step 2/3: raw input through frozen P via f̃/g̃
    rng = np.random.default_rng(2)
    raw_input_dim, latent_dim, raw_output_dim = 64, 16, 1
    W_f_tilde  = rng.standard_normal((latent_dim, raw_input_dim))
    W_p        = rng.standard_normal((latent_dim, latent_dim))   # frozen weights
    W_g_tilde  = rng.standard_normal((raw_output_dim, latent_dim))
    x_raw = rng.standard_normal(raw_input_dim)
    h_raw  = encoder_raw(x_raw, W_f_tilde)
    h_proc = processor(h_raw, W_p)            # P frozen — weights unchanged
    y_raw  = decoder_raw(h_proc, W_g_tilde)
    assert h_raw.shape  == (latent_dim,)
    assert y_raw.shape  == (raw_output_dim,)


def test_example_bellman_backup() -> None:
    # §RL example: one step of Value Iteration in abstract MDP
    num_states, num_actions, gamma = 3, 2, 0.9
    rng = np.random.default_rng(3)
    V = np.zeros(num_states)
    R = rng.uniform(0, 1, (num_states, num_actions))
    T = rng.dirichlet(np.ones(num_states), size=(num_states, num_actions))
    V_next = bellman_backup(V, R, T, gamma)
    assert V_next.shape == (num_states,)
    # with V=0, V_next = max_a R(s,a)
    expected = R.max(axis=1)
    np.testing.assert_allclose(V_next, expected, atol=1e-6)


def test_example_xlvin_bottleneck_comparison() -> None:
    # §RL example: XLVIN avoids bottleneck; ATreeC does not
    xlvin  = XLVIN_VS_ATREEC[0]
    atreec = XLVIN_VS_ATREEC[1]
    assert xlvin.hits_bottleneck  is False
    assert atreec.hits_bottleneck is True
    assert xlvin.low_data_advantage  is True
    assert atreec.low_data_advantage is False


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GNN processor architecture — the processor P is typically a Graph Neural
#            Network (message-passing); the paper treats architecture choice as a
#            survey item, not a novel contribution; the key idea is the blueprint
# uncovered: multi-algorithm training — single processor P can be trained on multiple
#            algorithms simultaneously, learning abstract commonalities; mentioned but
#            not the focus of this opinion paper
# uncovered: genome assembly application — briefly cited as evidence of NAR's breadth;
#            domain-specific and adds no mechanism beyond the blueprint above
# uncovered: CLRS benchmark — the algorithmic reasoning benchmark dataset is alluded to
#            but postdates this opinion piece; covered by a separate paper
# uncovered: Church-Turing thesis framing — used as philosophical motivation (§intro);
#            computationally illustrating it adds nothing beyond what is in the NTM file
