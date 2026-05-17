"""
Elman (1990) — "Finding Structure in Time"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── Simple Recurrent Network (SRN) architecture ───────────────────────────────
# Paper: Figure 2.  Input units + context units both feed hidden units;
# hidden units copy their activations to context units with fixed weight 1.0.
# Jordan (1986) fed *output* back; Elman feeds *hidden state* back — the key
# architectural difference (§ "Networks with Memory").

@dataclass
class SRNWeights:
    W_in:      np.ndarray   # shape (hidden, input)  — input → hidden
    W_ctx:     np.ndarray   # shape (hidden, hidden) — context → hidden (trained)
    W_out:     np.ndarray   # shape (output, hidden) — hidden → output
    b_hidden:  np.ndarray   # shape (hidden,)
    b_out:     np.ndarray   # shape (output,)
    # Recurrent context connections are fixed at 1.0 and NOT trained (§ "Networks with Memory", fn 3)


@dataclass
class SRNState:
    hidden:  np.ndarray   # h_t: current hidden-unit activations
    context: np.ndarray   # c_t: copy of h_{t-1}; initially 0.5 (§ "Networks with Memory", fn 2)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Activation function bounding values in (0, 1) — paper uses logistic sigmoid throughout."""
    return np.float64(1.0) / (np.float64(1.0) + np.exp(-x))  # type: ignore[no-any-return]


def srn_step(
    x_t: np.ndarray,        # current input vector (e.g. 1-hot word or 6-bit phoneme)
    state: SRNState,
    weights: SRNWeights,
) -> tuple[np.ndarray, SRNState]:
    """
    One forward step of the SRN.

    At time t:
      1. Concatenate x_t with c_t (context = copy of h_{t-1}).
      2. Compute new hidden activations h_t.
      3. Copy h_t → c_{t+1}  (fixed weight 1.0, no learning).
      4. Compute output prediction y_t.

    Paper: "At time t, the input units receive the first input in the sequence.
    The context units are initially set to 0.5." (§ "Networks with Memory")
    """
    h_t = sigmoid(
        weights.W_in  @ x_t          +  # external input
        weights.W_ctx @ state.context +  # recurrent state (paper: context units)
        weights.b_hidden
    )
    y_t = sigmoid(weights.W_out @ h_t + weights.b_out)  # prediction at time t
    new_state = SRNState(hidden=h_t, context=h_t.copy())  # context ← h_t (fixed weight 1.0)
    return y_t, new_state


def make_initial_state(n_hidden: int) -> SRNState:
    """Context units start at 0.5 (§ "Networks with Memory", fn 2)."""
    return SRNState(
        hidden=np.zeros(n_hidden),
        context=np.full(n_hidden, 0.5),
    )


# ── Implicit vs. explicit time representation ─────────────────────────────────
# Paper §"The Problem with Time": spatial/shift-register encoding of time has
# three flaws illustrated below.

def spatial_time_encoding(sequence: list[np.ndarray], max_len: int) -> np.ndarray:
    """
    Shift-register approach: represent a temporal sequence as a single padded vector.
    Paper's critique: (1) requires a buffer, (2) imposes rigid length limit,
    (3) confuses relative vs. absolute temporal position (§"The Problem with Time").
    """
    dim = sequence[0].shape[0] if sequence else 1
    out = np.zeros(max_len * dim)
    for i, vec in enumerate(sequence[:max_len]):
        out[i * dim : (i + 1) * dim] = vec
    return out  # paper: vectors displaced in time become geometrically distant in this space


def relative_vs_absolute_position_problem() -> tuple[np.ndarray, np.ndarray]:
    """
    Paper's concrete example (§"The Problem with Time"):
      v1 = [0,1,1,1,0,0,0,0,0,1]
      v2 = [0,0,0,1,1,1,0,0,0,1]
    Same local pattern, but the cosine similarity is low — the spatial encoding
    treats them as very different even though they encode the same sub-sequence.
    The SRN avoids this by letting time affect *processing* rather than *position*.
    """
    v1 = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 1], dtype=float)
    v2 = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1], dtype=float)
    cosine_sim = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    # cosine_sim ≪ 1.0 despite being "the same pattern displaced in time"
    return v1, v2


# ── Prediction task as self-supervised learning signal ─────────────────────────
# Paper: the network's task at each step is to *predict the next input*.
# Error on this task signals where temporal structure exists (§"Exclusive-OR",
# §"Structure in Letter Sequences", §"Discovering the Notion 'Word'").

def next_step_prediction_error(
    y_hat: np.ndarray,   # network output at time t
    x_next: np.ndarray,  # actual input at time t+1 (the teacher signal)
) -> float:
    """
    Mean squared prediction error.  Paper uses sum-of-squares (RMS) error.
    Low error → network has captured the temporal regularity at this position.
    High error → position is unpredictable (e.g., randomly chosen consonant).
    """
    return float(np.mean((y_hat - x_next) ** 2))


# ── Temporal XOR task ─────────────────────────────────────────────────────────
# Paper §"Exclusive-OR": XOR presented one bit at a time as a stream.
# Network: 1 input, 2 hidden, 1 output, 2 context units.
# Key finding: the SRN develops *frequency-sensitive* hidden units (detecting
# high-frequency alternation vs. low-frequency repetition) — a different
# solution than the static feedforward XOR uses.

def generate_temporal_xor_stream(n_pairs: int, rng: np.random.Generator) -> list[int]:
    """
    Produce a stream of the form [a, b, a XOR b, a', b', a' XOR b', ...].
    Paper: 3,000-bit stream trained for 600 passes (§"Exclusive-OR").
    """
    bits: list[int] = []
    for _ in range(n_pairs):
        a, b = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        bits.extend([a, b, a ^ b])
    return bits


def xor_predictability_schedule(stream: list[int]) -> list[float]:
    """
    Theoretical lower bound on error at each position.
    Position 0 in a triple (first bit): 0.5 — unpredictable.
    Position 1 in a triple (second bit): 0.5 — unpredictable.
    Position 2 in a triple (XOR result): 0.0 — fully predictable from previous two.
    Paper Figure 3 shows error closely tracking this schedule after training.
    """
    schedule: list[float] = []
    for i in range(len(stream)):
        pos_in_triple = i % 3
        schedule.append(0.0 if pos_in_triple == 2 else 0.5)
    return schedule


# ── Letter sequence task — phonetic feature vectors ───────────────────────────
# Paper §"Structure in Letter Sequences": six letters encoded as 6-bit feature vectors.
# Dimensions: [Consonantal, Vowel, Interrupted, High, Back, Voiced] (Table 1).
# Consonants (b, d, g) generate fixed vowel suffixes: b→bba, d→dii, g→guuu.

LetterName = str  # one of 'b', 'd', 'g', 'a', 'i', 'u'

# Table 1 from the paper (columns: Consonant, Vowel, Interrupted, High, Back, Voiced)
LETTER_VECTORS: dict[LetterName, np.ndarray] = {
    "b": np.array([1, 0, 1, 0, 0, 1], dtype=float),
    "d": np.array([1, 0, 1, 0, 1, 1], dtype=float),
    "g": np.array([1, 0, 1, 1, 1, 1], dtype=float),
    "a": np.array([0, 1, 0, 0, 0, 0], dtype=float),
    "i": np.array([0, 1, 0, 1, 0, 0], dtype=float),
    "u": np.array([0, 1, 0, 1, 1, 0], dtype=float),
}

# Rewrite rules: each consonant expands to itself + specific vowels
REWRITE_RULES: dict[LetterName, str] = {"b": "bba", "d": "dii", "g": "guuu"}


def expand_consonant_sequence(consonants: str) -> str:
    """Apply rewrite rules to produce the full letter stream (§"Structure in Letter Sequences")."""
    return "".join(REWRITE_RULES[c] for c in consonants)


def encode_letter_stream(letter_stream: str) -> list[np.ndarray]:
    """Convert a string of letter names to their feature vectors."""
    return [LETTER_VECTORS[c] for c in letter_stream]


# ── Predictability by feature dimension ───────────────────────────────────────
# Paper §"Structure in Letter Sequences", Figure 5:
# Bit 1 (Consonantal) has lower error than bit 4 (High) throughout, because:
#   - the network can predict *when* a consonant is coming (timing from vowel count)
#   - but cannot predict *which* consonant (High is consonant-specific)

def feature_predictability_contrast() -> dict[str, str]:
    """
    Explains why error on Consonantal (bit 0) < error on High (bit 3).
    Paper: "The network cannot know which consonant, but it can predict correctly
    that a consonant follows." (§"Structure in Letter Sequences")
    """
    return {
        "bit_0_consonantal": "low error — network knows *when* consonant comes from vowel count",
        "bit_3_high":        "high error — cannot predict which consonant, so High is unknown",
    }


# ── Word boundary discovery via prediction error ──────────────────────────────
# Paper §"Discovering the Notion 'Word'": the network sees a stream of letter
# vectors with no word-boundary markers. Error is HIGH at word onset (unpredictable
# first letter) and LOW mid-word (each letter constrains the next).
# Error signal acts as an implicit segmentation cue.

@dataclass
class WordBoundarySignal:
    position: int
    letter: str
    error: float
    at_word_onset: bool   # True when error spikes; correlates with word boundary


def error_as_segmentation_cue(
    errors: list[float],
    letters: list[str],
    threshold: float = 0.3,
) -> list[WordBoundarySignal]:
    """
    High error → likely word boundary; low error → within-word position.
    Paper Figure 6: "at the onset of each new word, the error is high".
    The boundary criterion is *graded*, not categorical — matches psycholinguistic
    finding that statistical cues to word boundaries are probabilistic.
    """
    return [
        WordBoundarySignal(i, l, e, e > threshold)
        for i, (l, e) in enumerate(zip(letters, errors))
    ]


# ── Distributed internal representations and lexical categories ───────────────
# Paper §"Discovering Lexical Classes from Word Order":
# 29-word vocabulary, 31-bit one-hot encoding, 150 hidden units.
# After training on next-word prediction, hidden unit activations cluster
# into noun/verb and semantic sub-classes — even though word vectors are orthogonal
# and carry no form-class information.

@dataclass
class HiddenActivationRecord:
    word:    str
    context: str           # preceding word or sentence position
    h:       np.ndarray    # 150-dim hidden activation vector at time of presentation


def composite_representation(
    records: list[HiddenActivationRecord],
    word: str,
) -> np.ndarray:
    """
    Average hidden activations across all contexts for a word → 'prototypical' representation.
    Paper: "all hidden unit activation patterns produced by a given word (in all its
    contexts) were averaged to yield a single 150-bit vector for each of the 29 unique words."
    (§"Discovering Lexical Classes from Word Order", fn 6)
    Warning: Plate (personal communication to Elman) notes this can introduce statistical
    artifact — should verify by clustering individual tokens too.
    """
    vecs = [r.h for r in records if r.word == word]
    if not vecs:
        return np.zeros(150)
    return np.mean(np.stack(vecs), axis=0)  # type: ignore[no-any-return]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Used to measure representational distance in cluster analysis (§"Types, Tokens")."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 0 else 0.0


# ── Hierarchical clustering of hidden representations ─────────────────────────
# Paper Figure 7: cluster tree reveals NOUN / VERB split, then semantic sub-groups
# (animate/inanimate, transitive/intransitive etc.) from co-occurrence alone.
# The hierarchy is *implicit* — it emerges in the geometry of activation space
# rather than from an architectural commitment (§"Discovering Lexical Classes").

def ward_linkage_step(
    clusters: list[list[np.ndarray]],
) -> tuple[int, int]:
    """
    Stub for one step of agglomerative hierarchical clustering (Ward linkage).
    Returns indices of the two clusters to merge.
    Paper uses this analysis on 150-dim hidden unit vectors; actual implementation
    would use scipy.cluster.hierarchy — omitted to stay in stdlib + numpy.
    """
    best_i, best_j, best_dist = 0, 1, math.inf
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            ci = np.mean(np.stack(clusters[i]), axis=0)
            cj = np.mean(np.stack(clusters[j]), axis=0)
            d  = float(np.linalg.norm(ci - cj))
            if d < best_dist:
                best_dist, best_i, best_j = d, i, j
    return best_i, best_j


# ── Type/token distinction via context-sensitive representation ────────────────
# Paper §"Types, Tokens, and Structured Representations":
# The same word in different syntactic positions gets slightly different hidden vectors.
# All tokens of a type cluster under one branch; token sub-clusters reflect context.
# This handles type/token without indexing or binding — a key contrast with symbolic systems.
# Paper: "John_1 bears the same spatial relationship to John_2 as Mary_1 bears to Mary_2."

@dataclass
class TokenRepresentation:
    word_type: str          # e.g. "boy"
    token_id:  int          # occurrence index in the stream
    context:   str          # preceding word(s) at presentation time
    h:         np.ndarray   # hidden unit activations: encodes *both* type and context


def token_distance_within_type(
    tokens: list[TokenRepresentation],
    word_type: str,
) -> float:
    """
    Average pairwise distance between token representations of the same word type.
    Should be smaller than cross-type distances, confirming type clusters.
    Paper: "No instance of any lexical item appears inappropriately in a branch
    belonging to another." (§"Types, Tokens")
    """
    vecs = [t.h for t in tokens if t.word_type == word_type]
    if len(vecs) < 2:
        return 0.0
    dists = [
        float(np.linalg.norm(vecs[i] - vecs[j]))
        for i in range(len(vecs))
        for j in range(i + 1, len(vecs))
    ]
    return sum(dists) / len(dists)


# ── Novel word generalisation ("zog" experiment) ──────────────────────────────
# Paper §"Discovering Lexical Classes": freeze network, introduce novel word "zog"
# in all positions where "man" would appear. Without further learning, the network
# assigns zog representations that cluster with man — demonstrating that the
# learned geometry generalises from distributional behaviour.

def novel_word_cluster_position(
    composite_representations: dict[str, np.ndarray],
    novel_word_repr: np.ndarray,
) -> str:
    """
    Find the existing word whose composite representation is nearest to the novel word.
    Paper: zog clusters with man because it appears in man's syntactic positions.
    """
    best_word, best_sim = "", -math.inf
    for word, vec in composite_representations.items():
        sim = cosine_similarity(vec, novel_word_repr)
        if sim > best_sim:
            best_sim, best_word = sim, word
    return best_word


# ── Likelihood vector evaluation ───────────────────────────────────────────────
# Paper §"Discovering Lexical Classes", evaluating sentence prediction:
# With sparse 1-hot outputs (1 of 31 bits on), always-off baseline reaches error ≈1.0.
# Final RMS = 0.88 looks unimpressive until compared against *likelihood vectors*
# (probability distribution over actual successors). RMS on likelihood comparison: 0.053;
# cosine similarity to likelihood vectors: 0.916. (§"Simple Sentences")

@dataclass
class LikelihoodVector:
    """
    Expected frequency vector: each element = P(word_i is the next word).
    Used only at test time; training uses actual 1-hot successors.
    Paper: "Training must be done on actual successors, because the point is to
    force the network to learn the probabilities." (§"Discovering Lexical Classes")
    """
    probs: np.ndarray   # shape (vocab_size,); sums to 1.0

    def cosine_with(self, output: np.ndarray) -> float:
        return cosine_similarity(self.probs, output)

    def rms_with(self, output: np.ndarray) -> float:
        return float(np.sqrt(np.mean((self.probs - output) ** 2)))


# ── Implicit memory = task-dependent internal state ────────────────────────────
# Core theoretical claim (§"Conclusions"): memory in the SRN is not a separate
# subsystem.  It is the hidden-state trajectory itself — shaped jointly by
# task demands and the sequential input.  "There is simply the representation
# of input patterns in the context of a given output function."

@dataclass
class MemoryAsTrajectory:
    """
    Conceptual wrapper illustrating that 'memory' = the sequence of hidden states h_0…h_T.
    There is no separate memory buffer; context units ARE the memory, and their
    content is inseparable from the task representation being built.
    """
    hidden_states: list[np.ndarray]   # h_0, h_1, …, h_T across the sequence

    def effective_memory_depth(self, threshold: float = 0.1) -> int:
        """
        Approximate how far back the current state is influenced by past inputs,
        measured as the lag beyond which state-to-state correlation drops below threshold.
        Paper notes memory is bounded by numeric precision, activation decay, and
        training regimen; exact capacity remains an open question (§"Conclusions").
        """
        T = len(self.hidden_states)
        if T < 2:
            return 0
        current = self.hidden_states[-1]
        for lag in range(1, T):
            past = self.hidden_states[T - 1 - lag]
            if cosine_similarity(current, past) < threshold:
                return lag
        return T - 1


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_srn_forward_step() -> None:
    # Verify one forward step copies hidden → context with correct shapes.
    n_in, n_hid, n_out = 6, 20, 6
    rng = np.random.default_rng(0)
    weights = SRNWeights(
        W_in=rng.standard_normal((n_hid, n_in)),
        W_ctx=rng.standard_normal((n_hid, n_hid)),
        W_out=rng.standard_normal((n_out, n_hid)),
        b_hidden=np.zeros(n_hid),
        b_out=np.zeros(n_out),
    )
    state = make_initial_state(n_hid)
    assert (state.context == 0.5).all(), "initial context should be 0.5"
    x_t = LETTER_VECTORS["b"]
    y_t, new_state = srn_step(x_t, state, weights)
    assert y_t.shape == (n_out,)
    assert np.allclose(new_state.context, new_state.hidden), "context must mirror hidden"
    assert not np.allclose(new_state.context, state.context), "state should change"


def test_example_spatial_time_vs_implicit() -> None:
    # Demonstrate that spatially encoded temporal patterns lose relative-position similarity.
    v1, v2 = relative_vs_absolute_position_problem()
    sim = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    assert sim < 0.7, "spatially displaced copies of the same pattern appear dissimilar"


def test_example_temporal_xor_stream() -> None:
    # Stream has triples [a, b, a^b]; position 2 in each triple is always predictable.
    rng = np.random.default_rng(42)
    stream = generate_temporal_xor_stream(10, rng)
    schedule = xor_predictability_schedule(stream)
    assert len(stream) == 30
    for i in range(2, len(stream), 3):     # every XOR result position
        assert schedule[i] == 0.0
    for i in range(0, len(stream), 3):     # every first-bit position
        assert schedule[i] == 0.5


def test_example_letter_sequence_expansion() -> None:
    # Check rewrite rules produce expected vowel suffixes.
    expanded = expand_consonant_sequence("bdg")
    assert expanded == "bbadiiguuu"
    vecs = encode_letter_stream(expanded)
    assert len(vecs) == 10
    # b is consonantal (bit 0 = 1), a is not (bit 0 = 0)
    assert LETTER_VECTORS["b"][0] == 1.0
    assert LETTER_VECTORS["a"][0] == 0.0


def test_example_word_boundary_from_error() -> None:
    # High error at word onset; low error mid-word.
    # Simulated error profile for the word "monkey": m(high) o(low) n(low) k(low) e(low) y(mid)
    letters = list("monkey")
    errors  = [0.45, 0.12, 0.08, 0.06, 0.10, 0.28]
    signals = error_as_segmentation_cue(errors, letters, threshold=0.3)
    assert signals[0].at_word_onset is True,  "first letter should be high-error (word onset)"
    assert signals[2].at_word_onset is False,  "mid-word letter should be low-error"


def test_example_composite_representation() -> None:
    # Average across contexts yields a stable 'type' vector.
    rng = np.random.default_rng(7)
    records = [
        HiddenActivationRecord("boy", f"ctx{i}", rng.standard_normal(150))
        for i in range(20)
    ]
    comp = composite_representation(records, "boy")
    assert comp.shape == (150,)
    missing = composite_representation(records, "girl")   # no girl records
    assert np.all(missing == 0.0)


def test_example_type_token_within_distance() -> None:
    # Tokens of the same type should be mutually closer than across types.
    rng = np.random.default_rng(3)
    center_boy  = rng.standard_normal(20)
    center_girl = rng.standard_normal(20)
    boys  = [TokenRepresentation("boy",  i, f"c{i}", center_boy  + rng.standard_normal(20) * 0.1) for i in range(5)]
    girls = [TokenRepresentation("girl", i, f"c{i}", center_girl + rng.standard_normal(20) * 0.1) for i in range(5)]
    d_within = token_distance_within_type(boys + girls, "boy")
    d_cross  = float(np.linalg.norm(center_boy - center_girl))
    assert d_within < d_cross, "within-type distance should be smaller than cross-type distance"


def test_example_likelihood_vector_evaluation() -> None:
    # Cosine metric captures shape similarity even when RMS is non-zero.
    probs = np.array([0.5, 0.3, 0.2])
    # Network output proportional to probs but not normalised to 1
    output = probs * 2.0
    lv = LikelihoodVector(probs)
    cos_sim = lv.cosine_with(output)
    rms = lv.rms_with(output)
    assert math.isclose(cos_sim, 1.0, abs_tol=1e-6), "parallel vectors have cosine 1.0"
    assert rms > 0, "RMS is non-zero even though shape is correct"


def test_example_novel_word_cluster() -> None:
    # Zog should cluster with man when it appears in man's positions.
    rng = np.random.default_rng(99)
    man_repr   = rng.standard_normal(20)
    woman_repr = man_repr + rng.standard_normal(20) * 0.1   # very similar to man
    verb_repr  = rng.standard_normal(20) * 5                # far away
    composites = {"man": man_repr, "woman": woman_repr, "chase": verb_repr}
    # zog behaves like man, so its representation approximates man's
    zog_repr = man_repr + rng.standard_normal(20) * 0.05
    nearest = novel_word_cluster_position(composites, zog_repr)
    assert nearest in ("man", "woman"), "novel word should cluster with human nouns, not verbs"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: backpropagation-through-time (BPTT) training — the paper uses standard
#   online backprop treating recurrent context as fixed input; BPTT not described
#   in depth, and coding it requires full unrolling logic beyond the paper's scope
# uncovered: principal components analysis of hidden-state trajectories — mentioned
#   as future work (§"Conclusions"); Elman (1989) tech report covers it separately
# uncovered: finite-state automaton experiments (Servan-Schreiber et al., 1988) —
#   referenced for follow-up memory-capacity analysis, not part of this paper
# uncovered: mathematical proof of representational capacity bounds — left open
#   by the paper; code would not add insight over the discursive treatment
# uncovered: discourse-level context across sentences — paper acknowledges this
#   limitation (§"Types, Tokens"); would require multi-sentence training setup
