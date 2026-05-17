"""
Elman (1993) — "Learning and development in neural networks: the importance of starting small"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

import numpy as np

# ── Grammar and sentence structure ────────────────────────────────────────────

class GrammaticalRole(Enum):
    SUBJECT   = auto()
    OBJECT    = auto()
    RELATIVE  = auto()   # head of a relative clause

class VerbArgType(Enum):
    TRANSITIVE         = auto()   # requires direct object (e.g., "chases")
    OPTIONALLY_TRANS   = auto()   # optionally takes object (e.g., "sees")
    INTRANSITIVE       = auto()   # precluded from taking object (e.g., "walks")

class Number(Enum):
    SINGULAR = auto()
    PLURAL   = auto()

@dataclass
class Noun:
    surface:  str
    number:   Number

@dataclass
class Verb:
    surface:  str
    arg_type: VerbArgType

@dataclass
class Sentence:
    """
    Semi-realistic artificial language from §I Simulations.
    Sentences can be simple (SV or SVO) or contain recursive relative clauses.
    Subject-verb number agreement must be maintained across arbitrary embedding depth.
    Example from paper: "girl who boys who feed cats walk"
    """
    subject:          Noun
    verb:             Verb
    direct_object:    Noun | None        = None    # None for intransitive / relative-clause extraction
    relative_clauses: list[Sentence]    = field(default_factory=list)  # recursive embedding (§Simulations)
    embedding_depth:  int               = 0        # 0 = main clause; increments per level of RC

# ── Word encoding ──────────────────────────────────────────────────────────────

VOCAB_SIZE = 29   # approximate vocabulary used in paper

def one_hot_word(word_index: int, vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """
    Paper §Simulations: "Each word was encoded as a vector of 0's in which a single
    bit was randomly set to 1." No grammatical-category, number, or meaning information
    is conveyed by the input encoding — the network must infer all of that.
    """
    vec = np.zeros(vocab_size, dtype=np.float32)
    vec[word_index] = 1.0
    return vec

# ── Simple Recurrent Network architecture ─────────────────────────────────────

@dataclass
class SRNWeights:
    """
    Weight matrices for the Simple Recurrent Network (Elman, 1990; Jordan, 1986).
    Architecture from §Simulations Fig. 1:
      input (29) → hidden (70) ← context (70, copy of prior hidden)
      hidden (70) → output (29)
    Context units receive a fixed 1:1 copy of the previous hidden-unit activations
    (fixed weight = 1.0, not trained), giving the network access to its own prior state.
    """
    W_ih: np.ndarray   # input  → hidden     shape (hidden, input)
    W_ch: np.ndarray   # context → hidden    shape (hidden, hidden); fixed at 1.0 per unit (copied)
    b_h:  np.ndarray   # hidden bias         shape (hidden,)
    W_ho: np.ndarray   # hidden → output     shape (output, hidden)
    b_o:  np.ndarray   # output bias         shape (output,)

def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Logistic activation function (§Property 4, Fig. 7).
    Maps net input to (0, 1). Slope is steepest near 0 — the region where units
    are most sensitive and most easily modified at the onset of learning.
    """
    return np.array(1.0 / (1.0 + np.exp(-x)))

def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    """
    f'(net) term in the weight-change equation (§Property 4).
    As units saturate (activations near 0 or 1) this derivative approaches 0,
    causing weight changes to shrink — the source of 'ossification' described
    in the paper: the more the network has learned (right or wrong), the less
    plastic it becomes.
    """
    s = sigmoid(x)
    return s * (1.0 - s)

@dataclass
class SRNState:
    """Hidden unit activations, carried forward as context for the next time step."""
    hidden:  np.ndarray   # shape (hidden,)  — the 'context units' at t+1 copy this
    context: np.ndarray   # shape (hidden,)  — copy of hidden from prior step (§Simulations)

def srn_step(
    weights: SRNWeights,
    word_vec: np.ndarray,
    state: SRNState,
) -> tuple[np.ndarray, SRNState]:
    """
    One forward pass through the SRN for a single input word.
    Returns (output_activation, next_state).
    The network is trained to predict the *next* word's probability distribution
    (§Simulations): "The network was trained to take one word at a time and predict
    what the next word would be."
    Prediction over a non-deterministic grammar forces the network to develop
    internal representations that encode grammatical structure.
    """
    net_h  = weights.W_ih @ word_vec + weights.W_ch @ state.context + weights.b_h
    hidden = sigmoid(net_h)                             # new hidden activation
    net_o  = weights.W_ho @ hidden + weights.b_o
    output = sigmoid(net_o)                             # predicted next-word distribution
    next_state = SRNState(hidden=hidden, context=hidden.copy())
    return output, next_state

# ── Memory window: the incremental-memory simulation ──────────────────────────

@dataclass
class MemoryWindow:
    """
    Represents limited working-memory capacity — the network analog of the gradual
    increase in attention/memory span during child development (§Incremental memory).
    Implemented by periodically resetting context units to 0.5 (neutral) instead of
    carrying forward the prior hidden state. See footnote 4 in the paper.
    """
    max_words: int    # how many words back the network 'remembers' before reset
    phase:     int    # training phase 1–5 (memory grows across phases)

MEMORY_SCHEDULE: list[tuple[int, int]] = [
    # (phase, max_words_before_reset) — §Incremental memory
    (1, 3),    # phase 1: reset every 3–4 words (paper: "every third or fourth word")
    (2, 4),    # phase 2: window 4–5 words
    (3, 5),    # phase 3: window 5–6 words
    (4, 6),    # phase 4: window 6–7 words
    (5, 9999), # phase 5: no interference (full recurrent feedback restored)
]

def context_after_reset(hidden_size: int = 70) -> np.ndarray:
    """
    When context is reset (simulating limited memory), units are set to 0.5 —
    the midpoint of the sigmoid range, producing neutral net input (footnote 4).
    """
    return np.full(hidden_size, 0.5, dtype=np.float32)

# ── Staged input: the incremental-input simulation ────────────────────────────

@dataclass
class TrainingPhase:
    """
    One phase in the five-phase incremental-input curriculum (§Incremental input).
    The network is discarded between phases ('the training data were discarded
    and the network was exposed to a new set of sentences').
    """
    phase:          int
    n_simple:       int   # simple sentences (SV / SVO without relative clauses)
    n_complex:      int   # sentences with one or more embedded relative clauses
    epochs:         int   # how many passes over this corpus before advancing

STAGED_INPUT_SCHEDULE: list[TrainingPhase] = [
    # §Incremental input: five phases, each 10 000 sentences total
    TrainingPhase(phase=1, n_simple=10_000, n_complex=0,      epochs=5),
    TrainingPhase(phase=2, n_simple=7_500,  n_complex=2_500,  epochs=5),
    TrainingPhase(phase=3, n_simple=5_000,  n_complex=5_000,  epochs=5),
    TrainingPhase(phase=4, n_simple=2_500,  n_complex=7_500,  epochs=5),
    TrainingPhase(phase=5, n_simple=0,      n_complex=10_000, epochs=5),
]

# ── Performance metric ─────────────────────────────────────────────────────────

def cosine_similarity(predicted: np.ndarray, target_distribution: np.ndarray) -> float:
    """
    §Incremental input: because the grammar is non-deterministic, error is measured
    as the cosine of the angle between predicted and empirically derived likelihood
    vectors rather than exact match. Mean cosine of 0.852 at end of training
    (perfect = 1.0, chance ≈ 0).
    """
    norm_p = np.linalg.norm(predicted)
    norm_t = np.linalg.norm(target_distribution)
    if norm_p == 0.0 or norm_t == 0.0:
        return 0.0
    return float(np.dot(predicted, target_distribution) / (norm_p * norm_t))

# ── Error surface and gradient descent ────────────────────────────────────────

@dataclass
class ErrorSurface:
    """
    Conceptual model of the weight-space error surface discussed in §Property 3 (Fig. 6).
    The surface is a function of all trainable weights; gradient descent navigates it.
    Key landmarks described in the paper:
      - global_minimum: the correct solution (point d in Fig. 6)
      - local_minima:   false solutions — the network can get trapped here (point e)
      - starting_point: random initialization near the centroid (point a)
    """
    n_weights:       int     # dimensionality of the surface
    global_minimum:  float   # error at the true solution
    local_minima:    list[float] = field(default_factory=list)  # error at false solutions

def weight_update(
    weight: float,
    learning_rate: float,   # η — scaling constant; small so learning occurs in small steps
    delta: float,           # δ_i — credit/blame signal for receiver unit i
    sender_activation: float,  # a_j — activation of sender unit j
) -> float:
    """
    Backpropagation weight-change equation (§Property 4):
        Δw_ij = η * δ_i * a_j
    The three-factor product means weight changes shrink when:
      - η is small (stability)
      - δ_i is small (unit not responsible for error)
      - a_j is small (sender not active) or when f'(net) → 0 (saturation)
    """
    return weight + learning_rate * delta * sender_activation

# ── Four properties of connectionist learning ─────────────────────────────────
# §II "How networks learn" identifies four properties that constrain gradient-descent
# networks — and explains why 'starting small' compensates for each.

class LearningConstraint(NamedTuple):
    """Named summary of one of the four limiting properties (§II)."""
    property_number: int
    name:            str
    description:     str
    compensation:    str   # how 'starting small' offsets this constraint

FOUR_PROPERTIES: list[LearningConstraint] = [
    LearningConstraint(
        property_number=1,
        name="Small sample statistics",
        description=(
            "Networks rely on representative data. Small N allows many competing "
            "generalizations; the network may commit to the wrong one. Risk is worst "
            "at the start of training when sample size is necessarily smallest."
        ),
        compensation=(
            "Starting small presents only simple sentences first. Small-sample risk "
            "is confined to the right subset — basic grammatical primitives — where "
            "the 'right' generalization is easy to find."
        ),
    ),
    LearningConstraint(
        property_number=2,
        name="Implicit experience representation",
        description=(
            "Training examples are not stored explicitly. Each pattern immediately "
            "modifies connection weights and is 'lost' — the network cannot revisit "
            "old data to generate alternative hypotheses (§Property 2)."
        ),
        compensation=(
            "By ensuring early exposure is to simple, reliable data, the implicit "
            "encoding of that experience lays a correct representational foundation "
            "before more complex data arrive."
        ),
    ),
    LearningConstraint(
        property_number=3,
        name="Continuity of search / local minima",
        description=(
            "Gradient descent produces small, continuous hypothesis changes. "
            "Once trapped in a local error minimum (wrong generalization), the network "
            "cannot make the large jump required to escape (§Property 3)."
        ),
        compensation=(
            "Simple data have fewer false solutions. The network's early commitment "
            "is to a correct generalization, so later complex data refine rather than "
            "derail the solution trajectory."
        ),
    ),
    LearningConstraint(
        property_number=4,
        name="Early flexibility vs. late rigidity (ossification)",
        description=(
            "Sigmoid saturation: as weights grow, f'(net) → 0, weight changes shrink. "
            "The network is most plastic early and ossifies as learning progresses. "
            "It is 'most inclined to use information at a point when that information "
            "may be least reliable' (§Property 4)."
        ),
        compensation=(
            "Starting small steers early, high-plasticity learning toward simple "
            "regularities. Later, when plasticity is low, the network only needs to "
            "refine an already-correct internal structure."
        ),
    ),
]

# ── XOR: the 'start big' counterexample ───────────────────────────────────────

XOR_TRUTH_TABLE: list[tuple[tuple[int, int], int]] = [
    # (inputs, output) — §II, the exclusive-OR demonstration
    # All four patterns must be seen from the start.
    # Withholding pattern (1,1)→0 until late causes the network to learn OR instead.
    ((1, 0), 1),
    ((0, 1), 1),
    ((0, 0), 0),
    ((1, 1), 0),   # critical pattern: if withheld, network learns OR (wrong generalization)
]

def xor_requires_full_data() -> bool:
    """
    §II: Harris (1991) showed that XOR (and the parity function generally) requires
    all training patterns from the outset. This is the *opposite* of the grammar result —
    demonstrating that 'start big' is sometimes necessary.
    The key distinction: XOR has no false-solution scaffolding; every pattern is needed
    to define the function boundary. Language has many primitives learnable from simple
    sentences first.
    Returns True to signal that incremental training is harmful for XOR.
    """
    return True

# ── Newport's 'less is more' hypothesis ───────────────────────────────────────

@dataclass
class NewportLessIsMore:
    """
    Empirical counterpart to the simulation results (§II, Newport 1988, 1990).
    Late learners of a second language outperform early learners on gross error counts
    *at comparable proficiency levels*, but their errors differ qualitatively.
    """
    early_learner_error_type:  str = "omission"   # young native learners omit morphological elements
    late_learner_error_type:   str = "frozen forms"  # adults freeze morphologically complex chunks
    explanation: str = (
        "Early learners with limited short-term memory perceive fewer forms and are "
        "forced to analyze compositional structure. Adults' greater storage capacity "
        "works against them: they can memorize opaque chunks rather than decomposing them. "
        "Reduced search space from limited capacity leads to better morphological analysis."
    )

# ── Hidden-unit state-space trajectories ──────────────────────────────────────

@dataclass
class HiddenStateTrajectory:
    """
    The sequence of hidden-unit activation vectors as a sentence is processed word by word.
    After training, PCA reveals that specific dimensions encode grammatical factors
    (§Simulations, Figs. 2–5):
      - PC2: singular/plural distinction of the main-clause subject
      - PC1+PC3: noun vs. verb; verb-argument type
      - PC1+PC11: depth of embedding
    Before training, no discernible structure exists (Fig. 5b).
    """
    sentence:   list[str]               # word sequence
    states:     list[np.ndarray]        # hidden-unit activation at each time step
    pc_dims:    dict[str, list[int]]    # which principal components encode which factor

def pca_project(
    states: list[np.ndarray],
    components: list[int],
) -> np.ndarray:
    """
    Project hidden-unit trajectories onto selected principal components for visualization.
    Used in §Simulations to produce Figs. 2–5 trajectory plots.
    Full PCA over 70 hidden units; selected dimensions are chosen to highlight
    number, grammatical category, verb-argument type, or embedding depth.
    """
    matrix = np.stack(states, axis=0)                    # (T, hidden)
    mean   = matrix.mean(axis=0)
    centered = matrix - mean
    # stub: real PCA would use SVD; return selected columns as proxy
    return np.array(centered[:, components])               # (T, len(components))

# ── 'Noise as curriculum' — the complementary strategy ────────────────────────

def add_training_noise(
    pattern: np.ndarray,
    std: float,
) -> np.ndarray:
    """
    §II (final paragraphs): the opposite developmental trick — 'arrange to have
    worse initial data.' Adding Gaussian noise to early training patterns keeps
    the network in a state of flux during early high-plasticity learning, preventing
    premature commitment to a local minimum. Both noisy-start and limited-memory-start
    achieve the same outcome through the same mechanism: a developmental schedule
    where initial capacity is reduced relative to the mature state.
    """
    noise = np.random.normal(0.0, std, size=pattern.shape).astype(np.float32)
    return pattern + noise

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_srn_forward_pass() -> None:
    # verifies one SRN time step propagates shapes correctly
    hidden_size = 70
    input_size  = VOCAB_SIZE
    rng = np.random.default_rng(0)
    weights = SRNWeights(
        W_ih=rng.standard_normal((hidden_size, input_size)).astype(np.float32) * 0.1,
        W_ch=rng.standard_normal((hidden_size, hidden_size)).astype(np.float32) * 0.1,
        b_h =np.zeros(hidden_size, dtype=np.float32),
        W_ho=rng.standard_normal((input_size, hidden_size)).astype(np.float32) * 0.1,
        b_o =np.zeros(input_size, dtype=np.float32),
    )
    state = SRNState(
        hidden =np.full(hidden_size, 0.5, dtype=np.float32),
        context=np.full(hidden_size, 0.5, dtype=np.float32),
    )
    word = one_hot_word(word_index=3)
    output, next_state = srn_step(weights, word, state)
    assert output.shape == (input_size,)
    assert next_state.hidden.shape == (hidden_size,)
    assert output.sum() > 0.0                  # not all-zero

def test_example_sigmoid_saturation() -> None:
    # demonstrates Property 4: slope → 0 at large inputs (ossification)
    mid_input   = np.array([0.0],  dtype=np.float32)
    large_input = np.array([10.0], dtype=np.float32)
    slope_mid   = sigmoid_derivative(mid_input)[0]
    slope_large = sigmoid_derivative(large_input)[0]
    assert slope_mid > slope_large             # mid-range is more plastic
    assert slope_large < 0.01                  # saturated units barely update

def test_example_memory_schedule() -> None:
    # verifies the five-phase memory schedule grows monotonically
    windows = [w for _, w in MEMORY_SCHEDULE]
    for i in range(len(windows) - 1):
        assert windows[i] <= windows[i + 1]   # memory only grows

def test_example_staged_input() -> None:
    # verifies staged curriculum moves from all-simple to all-complex
    for i in range(len(STAGED_INPUT_SCHEDULE) - 1):
        current = STAGED_INPUT_SCHEDULE[i]
        nxt     = STAGED_INPUT_SCHEDULE[i + 1]
        assert nxt.n_simple <= current.n_simple    # simple fraction shrinks
        assert nxt.n_complex >= current.n_complex  # complex fraction grows

def test_example_four_properties_completeness() -> None:
    # all four properties are present and numbered 1–4
    numbers = {p.property_number for p in FOUR_PROPERTIES}
    assert numbers == {1, 2, 3, 4}

def test_example_cosine_similarity_perfect() -> None:
    # cosine = 1.0 when predicted exactly matches target
    v = np.array([0.3, 0.5, 0.2], dtype=np.float32)
    assert math.isclose(cosine_similarity(v, v), 1.0, rel_tol=1e-5)

def test_example_xor_full_data() -> None:
    # XOR counter-example: all four patterns must be present
    assert xor_requires_full_data() is True
    assert len(XOR_TRUTH_TABLE) == 4

def test_example_noise_as_curriculum() -> None:
    # noisy start changes values but preserves shape
    rng = np.random.default_rng(42)
    pattern = one_hot_word(5)
    np.random.seed(42)
    noisy = add_training_noise(pattern, std=0.1)
    assert noisy.shape == pattern.shape
    assert not np.allclose(noisy, pattern)     # noise was added

def test_example_one_hot_encoding() -> None:
    # exactly one bit is 1; no grammatical information is conveyed by structure
    vec = one_hot_word(word_index=7)
    assert vec.sum() == 1.0
    assert vec[7] == 1.0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: principal component analysis implementation — PCA is used to visualize
#   learned representations (Figs. 2–5) but the visualization itself is incidental;
#   the concept is fully captured by the HiddenStateTrajectory dataclass and the
#   pca_project stub.
# uncovered: backpropagation-through-time (BPTT) — the paper uses standard
#   backpropagation applied to the unrolled SRN; the full BPTT algorithm requires
#   many lines of bookkeeping and does not add conceptual insight beyond the
#   weight_update function already illustrated.
# uncovered: Gold (1967) learnability theorem — mathematical proof that positive-only
#   data cannot identify languages beyond regular; code would not add insight over
#   the paper's textual argument.
# uncovered: Turkewitz & Kenny (1982) depth-of-field / size-constancy analogy —
#   empirical developmental psychology; no computational structure to model.
# uncovered: cross-entropy vs. mean-squared-error footnote — the paper notes that
#   cross-entropy avoids the saturation problem for output units but not hidden units;
#   marginal to the core contribution.
