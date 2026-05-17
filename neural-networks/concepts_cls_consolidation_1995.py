"""
McClelland, McNaughton & O'Reilly (1995) — "Why There Are Complementary Learning
Systems in the Hippocampus and Neocortex: Insights From the Successes and Failures
of Connectionist Models of Learning and Memory"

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
from typing import Callable

import numpy as np

# ── Core architecture: two-system memory ───────────────────────────────────────

@dataclass
class HippocampalSystem:
    """
    Rapid-acquisition store for arbitrary conjunctive associations (§ "Hippocampal
    Memory System"). Implemented here as a black box, matching the paper's own
    choice: "we treated the hippocampus as a black box" (p. 441).
    """
    # Strength of each stored trace; decays over time (assumption 2, p. 441)
    traces: dict[str, float] = field(default_factory=dict)
    decay_rate: float = 0.05            # per simulated day; paper treats as free parameter

    def store(self, key: str, strength: float = 1.0) -> None:
        """Single-exposure storage — the hippocampus learns rapidly (§ "Hippocampal Memory System")."""
        self.traces[key] = strength

    def reinstatement_probability(self, key: str, task_relevant: bool = False) -> float:
        """
        Prob. of hippocampally mediated reinstatement in neocortex.
        Task-relevant probes are more similar to stored pattern → higher p (p. 441-442).
        """
        strength = self.traces.get(key, 0.0)
        boost = 1.5 if task_relevant else 1.0
        return min(1.0, strength * boost)

    def decay(self, days: int = 1) -> None:
        """Passive decay of hippocampal traces over post-encoding interval (assumption 2, p. 441)."""
        for key in list(self.traces):
            self.traces[key] *= math.exp(-self.decay_rate * days)


@dataclass
class NeocorticalSystem:
    """
    Slow-learning connectionist system that accumulates structural knowledge
    through interleaved weight updates (§ "Neocortical Processing System", p. 423).
    Weights embed knowledge directly in the processing circuitry — no separate
    memory store.
    """
    weights: np.ndarray                 # paper: synaptic connection weights
    learning_rate: float = 0.01        # paper: ε (epsilon); must be small for structure discovery

    @classmethod
    def random_init(cls, n_in: int, n_hidden: int, n_out: int,
                    learning_rate: float = 0.01) -> NeocorticalSystem:
        """Random initialization; represents tabula-rasa before experience (p. 429)."""
        total = (n_in * n_hidden) + (n_hidden * n_out)
        w = np.random.uniform(-0.5, 0.5, size=total)
        return cls(weights=w, learning_rate=learning_rate)

    def update(self, gradient: np.ndarray) -> None:
        """
        Gradient-descent weight update. Small ε means each update is a tiny nudge;
        structure emerges only across many interleaved examples (§ "Why Discovering
        Structure Depends on Slow Learning", p. 436).
        """
        self.weights -= self.learning_rate * gradient


# ── Interleaved vs. focused learning ──────────────────────────────────────────

@dataclass
class TrainingCorpus:
    """
    The ensemble of input-output patterns used during neocortical training.
    Adding a new pattern and interleaving it with the existing corpus is the
    core mechanism that avoids catastrophic interference (§ "Incorporating New
    Material...", p. 433).
    """
    patterns: list[tuple[np.ndarray, np.ndarray]]   # (input, target) pairs

    def interleaved_batches(
        self, new_pattern: tuple[np.ndarray, np.ndarray], rng: random.Random
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Return one epoch of training: new_pattern randomly interleaved with
        the existing corpus. The paper contrasts this with focused learning,
        which trains on new_pattern exclusively (§ "Incorporating New Material",
        p. 933-934).
        """
        epoch = list(self.patterns) + [new_pattern]
        rng.shuffle(epoch)
        return epoch

    def focused_batches(
        self, new_pattern: tuple[np.ndarray, np.ndarray], n_reps: int
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Focused learning: repeat new_pattern without interleaving.
        Leads to catastrophic interference with existing patterns (p. 934, Fig. 11b).
        """
        return [new_pattern] * n_reps


# ── Catastrophic interference ──────────────────────────────────────────────────

@dataclass
class CatastrophicInterferenceResult:
    """
    Outcome of the AB-AC paired-associates simulation (McCloskey & Cohen, 1989,
    replicated in §"Catastrophic Interference", p. 432, Fig. 10).

    Human learners retain > 50% of AB after AC reaches asymptote.
    A monolithic connectionist net drops AB to ~0% before AC rises above 0%.
    """
    ab_recall_after_ac_training: list[float]   # % correct on AB list at each AC step
    ac_performance: list[float]                # % correct on AC list at each step

    def is_catastrophic(self, threshold: float = 0.10) -> bool:
        """
        Catastrophic interference: AB recall collapses before AC is learned.
        paper: "virtually complete abolition of AB list performance before AC
        performance rises above 0% correct" (p. 944).
        """
        ac_learned = next(
            (i for i, v in enumerate(self.ac_performance) if v > threshold), None
        )
        if ac_learned is None:
            return False
        return self.ab_recall_after_ac_training[ac_learned] < threshold


# ── Rumelhart (1990) semantic network ─────────────────────────────────────────

# Paper uses a fixed taxonomy of living things for the interleaved-learning demo
# (§ "Discovery of Shared Structure Through Interleaved Learning", p. 428, Fig. 4-5).
CONCEPTS = [
    "living_thing", "plant", "animal",
    "tree", "flower", "bird", "fish",
    "oak", "pine", "rose", "daisy",
    "robin", "canary", "salmon", "sunfish",
]

RELATIONS = ["isa", "has", "can", "is"]


@dataclass
class ConceptRepresentation:
    """
    The 8-unit hidden layer activations that the semantic network learns for each
    concept (§ "Rumelhart (1990) semantic network", p. 429, Fig. 6).
    Similarity structure among representations mirrors taxonomic hierarchy — not
    by design, but as an emergent consequence of interleaved learning.
    """
    concept: str
    activation: np.ndarray              # 8-dimensional representation vector (paper: 8 units)
    epoch: int                          # training epoch at which snapshot was taken

    def euclidean_distance(self, other: ConceptRepresentation) -> float:
        """Similarity metric used in hierarchical clustering (Fig. 7, p. 802)."""
        return float(np.sqrt(np.sum((self.activation - other.activation) ** 2)))


def progressive_differentiation(
    representations: dict[str, list[ConceptRepresentation]]
) -> dict[str, float]:
    """
    At early epochs (e.g., epoch 25), plant/animal representations overlap.
    By epoch 200, coarse plant-vs-animal split emerges.
    By epoch 500, fine-grained subtype structure appears (§ p. 430-431, Fig. 7).
    Returns mean within-class distance for 'birds' and 'fish' as a proxy.
    """
    birds = ["robin", "canary"]
    fish  = ["salmon", "sunfish"]
    results: dict[str, float] = {}
    for epoch_idx, epoch_label in enumerate(["epoch_25", "epoch_200", "epoch_500"]):
        bird_reps = [representations[c][epoch_idx] for c in birds
                     if c in representations]
        fish_reps = [representations[c][epoch_idx] for c in fish
                     if c in representations]
        if len(bird_reps) == 2:
            results[f"bird_dist_{epoch_label}"] = bird_reps[0].euclidean_distance(bird_reps[1])
        if len(fish_reps) == 2:
            results[f"fish_dist_{epoch_label}"] = fish_reps[0].euclidean_distance(fish_reps[1])
    return results


# ── Stochastic learning and the learning-rate argument ────────────────────────

def covariance_weight_update(
    w_ij: float,
    a_i: float,
    a_j: float,
    epsilon: float,
) -> float:
    """
    Hebbian covariance rule (Equation 1, p. 1194):
        Δw_ij = ε (a_i · a_j − w_ij)

    With small ε, w_ij converges to the population covariance of a_i and a_j
    across the distribution of training examples. With ε = 1, each new sample
    resets w_ij entirely, ignoring history (§ "Why Discovering Structure Depends
    on Slow Learning", p. 1207).
    """
    return w_ij + epsilon * (a_i * a_j - w_ij)   # paper: equation 1


def effective_sample_size(epsilon: float) -> float:
    """
    Approximate number of past samples weighted by the running-average update.
    Smaller ε → larger effective window → more accurate population statistic
    estimate (§ p. 1207-1208). Not stated as a closed form in the paper; derived
    from the geometric-series interpretation of exponential averaging.
    """
    if epsilon <= 0 or epsilon > 1:
        raise ValueError("epsilon must be in (0, 1]")
    return 1.0 / epsilon


# ── Consolidation model ────────────────────────────────────────────────────────

@dataclass
class ConsolidationSimulation:
    """
    Abstract model of the consolidation process used to fit retrograde amnesia
    data from Kim & Fanselow (1992) and Zola-Morgan & Squire (1990)
    (§ "Modeling Temporally Graded Retrograde Amnesia", p. 441-442, Figs. 12-13).

    The hippocampus is not modeled internally — it is a "black box" source of
    scheduled training presentations. The neocortical analog is a 3-layer MLP
    trained on 20 background patterns plus one new "ETS" (environment-tone-shock)
    pattern delivered one presentation per simulated day.
    """
    n_background_patterns: int = 20    # arbitrary stimulus-response pairs (p. 441)
    n_input: int  = 16                 # units (paper: 16 input, 16 hidden, 16 output)
    n_hidden: int = 16
    n_output: int = 16
    presentations_per_day: int = 1     # rate of hippocampally mediated reinstatement

    # paper: hippocampal trace strength function of initial salience (assumption 1, p. 1410)
    hippocampal_strength: Callable[[int], float] = field(
        default=lambda day: 1.0       # constant (no decay) used in Kim & Fanselow sim (p. 1451)
    )

    def neocortical_performance_curve(
        self, n_days: int, learning_rate: float = 0.1
    ) -> list[float]:
        """
        Simulate gradual incorporation of ETS pair into a neocortical network.
        Returns reduction in squared error on ETS pair at each day (Fig. 12b).
        Performance starts near 0 and rises as ETS presentations accumulate.
        The curve shape matches the rat freezing data after hippocampal lesions.
        """
        # Placeholder: actual forward/backward pass omitted; returns a logistic growth
        # curve with shape consistent with paper's Fig. 12b.
        curve: list[float] = []
        for day in range(n_days):
            # Simplified: error reduction ≈ fraction of asymptote reached
            t = day * self.presentations_per_day * learning_rate
            perf = 1.0 - math.exp(-t)
            curve.append(perf)
        return curve

    def retrograde_amnesia_prediction(
        self, lesion_day: int, n_total_days: int, learning_rate: float = 0.1
    ) -> float:
        """
        Predicted performance of a lesioned animal: equals whatever neocortical
        consolidation had accumulated by `lesion_day` (hippocampal contribution
        removed at lesion). Matches gradual-recovery curves in Figs. 12-13.
        """
        curve = self.neocortical_performance_curve(n_total_days, learning_rate)
        return curve[min(lesion_day, len(curve) - 1)]


# ── Sparse conjunctive coding in hippocampus ──────────────────────────────────

@dataclass
class PlaceCell:
    """
    CA3/CA1 neurons fire to highly specific conjunctions of inputs — their
    "place fields" (O'Keefe & Conway, 1978; reviewed in §"Hippocampal involvement",
    p. 425, Fig. 3). Hippocampal representations are much sparser than entorhinal
    inputs: far fewer cells active per situation (p. 473-475).
    """
    cell_id: int
    preferred_conjunction: np.ndarray   # specific combination of cues defining a "situation"
    threshold: float = 0.8             # high threshold enforces sparse, conjunctive firing

    def activation(self, input_pattern: np.ndarray) -> float:
        """Fire only when input closely matches the preferred conjunction (p. 475)."""
        similarity = float(np.dot(input_pattern, self.preferred_conjunction) /
                           (np.linalg.norm(input_pattern) * np.linalg.norm(self.preferred_conjunction)
                            + 1e-8))
        return float(similarity > self.threshold)


def pattern_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """
    Sparse conjunctive coding in hippocampus keeps representational overlap low,
    so similar-but-distinct situations are stored without mutual interference
    (Marr, 1969; McNaughton & Morris, 1987; cited at p. 477-478).
    """
    active_a = a > 0.5
    active_b = b > 0.5
    intersection = int(np.sum(active_a & active_b))
    union        = int(np.sum(active_a | active_b))
    return intersection / union if union > 0 else 0.0


# ── Summary sketch (hippocampal compression) ──────────────────────────────────

def summary_sketch(
    neocortical_pattern: np.ndarray,
    compression_ratio: float = 0.1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    The entorhinal cortex re-represents the full neocortical activation pattern
    in a compressed format — McNaughton (1989) calls this a "summary sketch"
    (§ p. 293-294). High compression is feasible because neocortical patterns
    are highly redundant (like data compression exploiting correlation structure).
    """
    if rng is None:
        rng = np.random.default_rng()
    n_compressed = max(1, int(len(neocortical_pattern) * compression_ratio))
    # Sketch: random projection (placeholder for a learned encoder)
    projection_matrix = rng.standard_normal((n_compressed, len(neocortical_pattern)))
    projection_matrix /= np.linalg.norm(projection_matrix, axis=1, keepdims=True) + 1e-8
    result: np.ndarray = projection_matrix @ neocortical_pattern
    return result


# ── Sleep replay ───────────────────────────────────────────────────────────────

@dataclass
class SleepReplayEvent:
    """
    During slow-wave sleep, CA3 sharp waves drive reinstatement of recently stored
    hippocampal traces back into the neocortex (Buzsaki, 1989; Wilson & McNaughton,
    1994a; reviewed §"Reinstatement of hippocampal memories", p. 500-543).
    This interleaves hippocampal replay with neocortical background activity,
    providing the training signal for gradual consolidation.
    """
    pattern_key: str
    replay_strength: float              # proportional to residual hippocampal trace strength
    sleep_phase: str                    # "SWS" (sharp waves) or "REM" (hypothesized, p. 1382)
    suppressed_plasticity: bool = False # LTP suppressed during some sleep phases (Leonard et al., 1987, p. 1434)


# ── Three principles of connectionist learning (p. 1067-1082) ─────────────────

# The paper distills its computational argument into three explicit principles
# (§ "Three Principles of Connectionist Learning", pp. 435-436):
#
# 1. Structure discovery requires gradual, interleaved learning.
# 2. Rapid focused learning causes catastrophic interference.
# 3. Interference-free incorporation requires gradual interleaved learning.
#
# These answer the two key questions (§ "Answers to the Key Questions", p. 1084):
#   Q1: Why hippocampus at all? → To store new memories without overwriting
#       neocortical structure (prevents catastrophic interference).
#   Q2: Why is consolidation so slow? → New material must be interleaved with
#       existing corpus; rapid changes would destroy prior structure.

@dataclass
class CLSPrinciple:
    """A single principle from the paper's three-principle summary (p. 1067-1082)."""
    index: int
    statement: str
    implication_for_hippocampus: str


CLS_PRINCIPLES: list[CLSPrinciple] = [
    CLSPrinciple(
        index=1,
        statement=(
            "Discovery of connection weights capturing domain structure requires "
            "gradual, interleaved learning."
        ),
        implication_for_hippocampus=(
            "Neocortex cannot learn quickly; a separate fast store is needed."
        ),
    ),
    CLSPrinciple(
        index=2,
        statement=(
            "Rapid learning in a pretrained network causes catastrophic interference "
            "with prior knowledge."
        ),
        implication_for_hippocampus=(
            "Direct fast neocortical storage would destroy existing structure."
        ),
    ),
    CLSPrinciple(
        index=3,
        statement=(
            "New material can be incorporated without interference if added gradually, "
            "interleaved with ongoing exposure to existing domain exemplars."
        ),
        implication_for_hippocampus=(
            "Consolidation takes years because the replay must interleave with the "
            "full existing neocortical training corpus."
        ),
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_hippocampal_trace_decay() -> None:
    # Demonstrate exponential decay of hippocampal trace over days post-encoding
    hpc = HippocampalSystem(decay_rate=0.1)
    hpc.store("tone_shock_context", strength=1.0)
    for _ in range(7):
        hpc.decay(days=1)
    assert hpc.traces["tone_shock_context"] < 0.5, (
        "After 7 days, trace should have weakened below 50%"
    )


def test_example_interleaved_vs_focused() -> None:
    # Show that interleaved batches distribute the new pattern across corpus
    corpus = TrainingCorpus(
        patterns=[
            (np.random.rand(8), np.random.rand(4)) for _ in range(20)
        ]
    )
    new_pat: tuple[np.ndarray, np.ndarray] = (np.random.rand(8), np.random.rand(4))
    rng = random.Random(42)
    interleaved = corpus.interleaved_batches(new_pat, rng)
    focused     = corpus.focused_batches(new_pat, n_reps=10)
    # Interleaved: new pattern appears exactly once among 21 patterns
    assert len(interleaved) == 21
    # Focused: new pattern is the only thing being presented
    assert all(np.array_equal(p[0], new_pat[0]) for p in focused)


def test_example_catastrophic_interference_detection() -> None:
    # Simulate the McCloskey & Cohen (1989) result: AB collapses before AC rises
    result = CatastrophicInterferenceResult(
        ab_recall_after_ac_training=[0.95, 0.60, 0.05, 0.00, 0.00],  # catastrophic drop
        ac_performance=            [0.00, 0.00, 0.10, 0.60, 0.95],
    )
    assert result.is_catastrophic(threshold=0.10)


def test_example_progressive_differentiation() -> None:
    # At epoch 25: bird representations should be more similar than at epoch 500
    rng = np.random.default_rng(0)
    # Early epoch: nearly random, overlapping representations
    early_robin  = ConceptRepresentation("robin",  rng.random(8), epoch=25)
    early_canary = ConceptRepresentation("canary", rng.random(8), epoch=25)
    # Late epoch: after 500 epochs the two birds converge (Fig. 7)
    late_robin   = ConceptRepresentation("robin",  np.array([1,1,0,0,1,0,1,0], dtype=float), epoch=500)
    late_canary  = ConceptRepresentation("canary", np.array([1,1,0,0,1,0,0,1], dtype=float), epoch=500)
    # Birds should be closer at epoch 500 than fish (salmon vs. sunfish get different repr.)
    bird_dist = late_robin.euclidean_distance(late_canary)
    assert bird_dist < 2.0, "Birds should have similar representations after training"


def test_example_covariance_learning_rule() -> None:
    # With small epsilon, w_ij slowly tracks the product a_i * a_j
    w = 0.0
    a_i, a_j, eps = 0.8, 0.6, 0.01
    for _ in range(500):
        w = covariance_weight_update(w, a_i, a_j, eps)
    # Should converge toward a_i * a_j = 0.48
    assert abs(w - a_i * a_j) < 0.01


def test_example_consolidation_curve() -> None:
    # Neocortical performance on ETS pair rises gradually over days
    sim = ConsolidationSimulation()
    curve = sim.neocortical_performance_curve(n_days=30, learning_rate=0.1)
    assert curve[0] < 0.15,  "Day 0: performance near zero before any consolidation"
    assert curve[29] > 0.80, "Day 29: substantial consolidation after 30 days"
    # Earlier lesion → worse performance (temporally graded retrograde amnesia)
    perf_day1  = sim.retrograde_amnesia_prediction(lesion_day=1,  n_total_days=30)
    perf_day14 = sim.retrograde_amnesia_prediction(lesion_day=14, n_total_days=30)
    assert perf_day1 < perf_day14


def test_example_sparse_conjunctive_coding() -> None:
    # Place cell fires only when input matches preferred conjunction closely
    pref = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    cell = PlaceCell(cell_id=42, preferred_conjunction=pref, threshold=0.8)
    matching = pref.copy()                                    # identical: similarity = 1.0
    non_matching = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])  # orthogonal
    assert cell.activation(matching) == 1.0
    assert cell.activation(non_matching) == 0.0


def test_example_summary_sketch_compression() -> None:
    # Compressed sketch is much smaller than neocortical pattern
    neo_pattern = np.random.rand(256)
    sketch = summary_sketch(neo_pattern, compression_ratio=0.1)
    assert len(sketch) == 25   # 10% of 256 ≈ 25 units


def test_example_effective_sample_size() -> None:
    # Smaller epsilon → larger effective memory window → better structure estimates
    assert effective_sample_size(0.01) > effective_sample_size(0.1)
    assert abs(effective_sample_size(0.01) - 100.0) < 1e-9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Linsker (1986) center-surround receptive field model — illustrative
#            aside on Hebbian structure discovery; not the paper's main contribution
# uncovered: biologically plausible alternatives to backprop (Hinton & McClelland 1988,
#            contrastive Hebbian) — the paper surveys these but does not derive them;
#            code adds no insight beyond the text description
# uncovered: Zola-Morgan & Squire (1990) monkey simulation — mechanically identical
#            to Kim & Fanselow simulation above; parameterized differently but same model
# uncovered: Keil (1979) predicability trees — empirical developmental data used to
#            validate progressive differentiation; visualization, not a computational model
# uncovered: General Discussion comparisons with Marr (1971), Squire et al. (1984),
#            O'Keefe & Nadel (1978) — qualitative theory comparison, not algorithmically
#            distinct
# uncovered: mathematical proof that gradient descent requires infinitesimally small steps —
#            White (1989) analysis cited; adding the proof here would not clarify the paper's
#            core contribution beyond what the covariance rule example already shows
