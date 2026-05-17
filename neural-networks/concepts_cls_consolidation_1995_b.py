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

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np

# ── Core vocabulary ───────────────────────────────────────────────────────────

# The paper's central claim: mammalian memory exploits TWO complementary systems.
# Neocortex  — slow, interleaved learner; extracts structure across experiences
# Hippocampus — fast, one-shot learner; binds arbitrary conjunctions for a single episode

# ── Neocortical learning system ───────────────────────────────────────────────

@dataclass
class NeocorticalSystem:
    """Distributed connection-weight store; slow, interleaved updates (§"Neocortical
    Processing System").  Knowledge is embedded in the weights that *carry out*
    the tasks — there is no separate storage medium."""
    weights: np.ndarray          # W: connection-weight matrix among processing units
    learning_rate: float = 0.01  # ε (epsilon): small value is essential — paper §"Why
                                  # Discovering Structure Depends on Slow Learning"

    def update(self, input_act: np.ndarray, target_act: np.ndarray) -> None:
        """Single gradient-descent step.  Equation (1) in the paper (Hebbian/covariance
        form) shows ΔW_ij = ε(a_i * a_j − W_ij).  Back-prop is the multilayer
        generalisation used in the Rumelhart (1990) semantic-network simulations."""
        error = target_act - input_act @ self.weights  # simplification
        self.weights += self.learning_rate * np.outer(input_act, error)


# ── Hippocampal memory system ─────────────────────────────────────────────────

@dataclass
class HippocampalSystem:
    """Rapid, one-shot store for arbitrary conjunctions of currently active neocortical
    patterns (§"The Hippocampal Memory System").  Representations are sparse and
    conjunctive — very few neurons fire for any given situation (§evidence, CA1/CA3
    place-field data, Figure 3)."""

    # Storage: each row is a stored "summary sketch" (McNaughton 1989) — a compressed
    # encoding of the full neocortical pattern active at encoding time.
    traces: list[np.ndarray] = field(default_factory=list)

    # Decay constant: hippocampal traces decay over time; the *race* between decay
    # and neocortical consolidation determines what survives long-term (§"Arbitrary
    # Associations, Quasi-Regularity, and Memory for Facts and Experiences").
    decay_rate: float = 0.05     # paper treats this as a key parameter in the model
                                  # of retrograde amnesia (Figure 14, Table 1)

    def encode(self, neocortical_pattern: np.ndarray) -> int:
        """Rapid binding: one or few exposures sufficient (§"anterograde amnesia"
        discussion).  Returns index of the stored trace."""
        sparse = _sparsify(neocortical_pattern)   # paper: hippocampus re-represents
                                                   # neocortex in "compressed format"
                                                   # via entorhinal cortex bottleneck
        self.traces.append(sparse)
        return len(self.traces) - 1

    def reinstate(self, cue: np.ndarray, threshold: float = 0.5) -> np.ndarray | None:
        """Pattern completion: a partial cue activates the stored attractor.
        Paper §"The Hippocampal Memory System": synaptic changes make the stored
        pattern an *attractor*; fragments tend to converge toward it.
        Returns None if no trace is activated above threshold."""
        if not self.traces:
            return None
        similarities = np.array([_cosine(cue, t) for t in self.traces])
        best_idx = int(np.argmax(similarities))
        if similarities[best_idx] >= threshold:
            return self.traces[best_idx]
        return None

    def decay_all(self) -> None:
        """Off-line decay of hippocampal traces.  Used in retrograde-amnesia
        simulations: traces laid down long before a lesion have mostly decayed,
        leaving only consolidated neocortical weight changes."""
        self.traces = [t * (1.0 - self.decay_rate) for t in self.traces]

    def lesion(self) -> None:
        """Simulate hippocampal system lesion: all stored traces are destroyed.
        Recent memories (not yet consolidated) are lost; remote memories (already
        incorporated into neocortex via interleaved reinstatement) survive —
        this is *temporally graded retrograde amnesia* (§Figure 1)."""
        self.traces.clear()


# ── Consolidation pipeline ────────────────────────────────────────────────────

@dataclass
class ConsolidationSystem:
    """Bridges the two complementary systems.  The hippocampus acts as the *teacher*
    of the neocortex (paper §"Reinstatement and Consolidation"): it reinstates stored
    episodes — during active recall, reminiscence, and off-line states including sleep —
    providing training signals that are interleaved with other ongoing experience."""

    neocortex: NeocorticalSystem
    hippocampus: HippocampalSystem

    def offline_replay(self, n_replays: int, other_patterns: Sequence[np.ndarray]) -> None:
        """Sharp-wave reinstatement during slow-wave sleep (Wilson & McNaughton 1994b)
        interleaves hippocampal memory reactivations with ongoing neocortical patterns.
        Each reinstatement provides a small, interleaved nudge toward the episode's
        structure, allowing gradual incorporation without catastrophic interference."""
        for trace in self.hippocampus.traces:
            for _ in range(n_replays):
                # Interleave: for every reinstatement of the new trace, expose the
                # neocortex to an existing pattern from the corpus as well.
                for corpus_pattern in other_patterns:
                    self.neocortex.update(corpus_pattern, corpus_pattern)  # reinforce old
                self.neocortex.update(trace, trace)   # incorporate new episode gradually


# ── Interleaved vs. focused learning ─────────────────────────────────────────

@dataclass
class LearningSchedule:
    """Paper §"Discovery of Shared Structure Through Interleaved Learning" and
    §"Incorporating New Material": the *schedule* of exposure is the key variable.

    Focused learning  — new item presented repeatedly without other corpus items.
      Consequence: rapid initial acquisition BUT catastrophic interference with
      previously learned associations (McCloskey & Cohen 1989, Figure 10b).

    Interleaved learning — new item interleaved with all other training examples.
      Consequence: slow initial acquisition BUT near-zero interference; eventually
      the new knowledge is woven into the existing weight structure.
    """
    mode: str  # "focused" | "interleaved"

    def build_training_sequence(
        self,
        new_item: tuple[np.ndarray, np.ndarray],
        corpus: list[tuple[np.ndarray, np.ndarray]],
        n_exposures: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the ordered sequence of (input, target) pairs to be fed to the
        neocortex's update() loop."""
        if self.mode == "focused":
            # Concentrated repetition: new item only, then switch back to corpus.
            return [new_item] * n_exposures
        else:  # interleaved
            # Each presentation of the new item is flanked by corpus examples.
            schedule: list[tuple[np.ndarray, np.ndarray]] = []
            corpus_cycle = list(corpus) * (n_exposures // max(len(corpus), 1) + 1)
            for i in range(n_exposures):
                schedule.append(corpus_cycle[i % len(corpus)])
                schedule.append(new_item)
            return schedule


# ── Catastrophic interference ─────────────────────────────────────────────────

def catastrophic_interference_demo(
    weights: np.ndarray,
    ab_pairs: list[tuple[np.ndarray, np.ndarray]],   # first list: A→B
    ac_pairs: list[tuple[np.ndarray, np.ndarray]],   # second list: A→C (same A, new C)
    lr: float = 0.5,                                  # *large* learning rate → catastrophic
) -> tuple[float, float]:
    """Demonstrates McCloskey & Cohen (1989) catastrophic interference: after training
    on AB to criterion, switching immediately to AC with large per-pattern updates
    causes near-total loss of AB recall before AC reaches any correct performance.

    Returns (AB_recall_after_AC_training, AC_recall_at_end) — both as fraction correct.
    The AB recall should be close to 0.0 for large lr (focused learning regime).
    """
    w = weights.copy()
    # Train AB
    for inp, tgt in ab_pairs * 20:
        w += lr * np.outer(inp, tgt - inp @ w)
    # Train AC (focused, large lr)
    for inp, tgt in ac_pairs * 20:
        w += lr * np.outer(inp, tgt - inp @ w)
    # Evaluate AB
    ab_correct = sum(
        float(np.argmax(inp @ w) == np.argmax(tgt)) for inp, tgt in ab_pairs
    ) / len(ab_pairs)
    ac_correct = sum(
        float(np.argmax(inp @ w) == np.argmax(tgt)) for inp, tgt in ac_pairs
    ) / len(ac_pairs)
    return ab_correct, ac_correct


# ── Sparse conjunctive coding ──────────────────────────────────────────────────

def _sparsify(pattern: np.ndarray, keep_fraction: float = 0.05) -> np.ndarray:
    """Hippocampal representations are *sparse*: far fewer neurons are active than
    in the entorhinal input (Barnes et al. 1990, Quirk et al. 1990 cited in §evidence).
    Sparseness reduces representational overlap, so episodes that share features
    can still have nearly orthogonal hippocampal codes — preventing crosstalk
    at rapid-learning rates (Marr 1969; O'Reilly & McClelland 1994)."""
    threshold = np.percentile(np.abs(pattern), 100 * (1 - keep_fraction))
    sparse = pattern.copy()
    sparse[np.abs(sparse) < threshold] = 0.0
    return sparse


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Pattern similarity used for attractor completion in hippocampal recall."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ── Temporally graded retrograde amnesia model ────────────────────────────────

@dataclass
class RetrogradeAmnesiaModel:
    """Simplified model of Figure 14 / Table 1: hippocampal trace strength
    decays over time; neocortical weight changes accumulate from interleaved
    reactivation.  After a hippocampal lesion, performance on items encoded
    *recently* (strong hippocampal trace, little neocortical consolidation) drops
    to near chance, while performance on *remote* items (mostly consolidated into
    neocortex) is spared — producing the temporally graded gradient.

    Paper fits this functional form to rat (Kim & Fanselow 1992; Winocur 1990),
    primate (Zola-Morgan & Squire 1990), and human ECT (Squire & Cohen 1979) data."""

    consolidation_rate: float   # γ: rate at which neocortical weights grow per unit time
    hippocampal_decay:  float   # δ: rate at which hippocampal traces decay per unit time

    def hippocampal_strength(self, days_since_encoding: float) -> float:
        """H(t) = exp(−δ·t).  Recent events have strong traces; remote events have weak."""
        return float(np.exp(-self.hippocampal_decay * days_since_encoding))

    def neocortical_strength(self, days_since_encoding: float) -> float:
        """N(t) = 1 − exp(−γ·t).  Consolidation builds slowly from zero."""
        return float(1.0 - np.exp(-self.consolidation_rate * days_since_encoding))

    def predicted_performance(
        self,
        days_since_encoding: float,
        lesioned: bool = False,
    ) -> float:
        """Total memory performance = hippocampal + neocortical contributions.
        After lesion, hippocampal component is zeroed — only neocortical remains.
        The characteristic *dip then recovery* seen in Figure 1 arises when
        recent items (high H, low N) are lesioned; performance rises as delay
        increases because N has had time to grow."""
        h = 0.0 if lesioned else self.hippocampal_strength(days_since_encoding)
        n = self.neocortical_strength(days_since_encoding)
        return min(h + n, 1.0)


# ── Semantic memory & progressive differentiation ─────────────────────────────

@dataclass
class ConceptNode:
    """One node in the living-things taxonomy used by Rumelhart (1990) §Figure 4.
    After interleaved training, similar concepts acquire similar distributed
    representations — the internal representations (Figure 6) cluster into the
    known hierarchical structure even though no hierarchy was ever explicitly taught."""
    name: str
    # Learned distributed representation over 8 concept-representation units (Figure 5).
    representation: np.ndarray = field(default_factory=lambda: np.zeros(8))

    def similarity_to(self, other: ConceptNode) -> float:
        """Paper uses Euclidean distance in the clustering analyses (Figure 7);
        here we use cosine for symmetry."""
        return _cosine(self.representation, other.representation)


@dataclass
class SemanticNetwork:
    """Rumelhart (1990) proposition network (Figure 5 schematic).  Takes (concept,
    relation) pairs as input; predicts the set of true completions.  The key result:
    after interleaved training, the *internal representations* self-organise to mirror
    the taxonomic hierarchy of the domain even though only individual propositions
    were presented as training data (§"Discovery of Shared Structure")."""

    concepts: dict[str, ConceptNode] = field(default_factory=dict)
    # Relation terms the network handles: isa, has, can, is
    relations: list[str] = field(default_factory=lambda: ["isa", "has", "can", "is"])

    def add_concept(self, name: str) -> None:
        self.concepts[name] = ConceptNode(name=name)

    def progressive_differentiation_order(self) -> list[list[str]]:
        """Coarse-to-fine ordering of concept distinctions that emerge during training
        (Figure 7, §"Keil (1979) developmental findings").
          Epoch 25:  all representations near-random, no clustering
          Epoch 200: plant vs. animal split visible
          Epoch 500: trees vs. flowers, birds vs. fish fully differentiated
        This mirrors Keil's (1979) predicability trees across age groups (Figure 8)."""
        return [
            ["plant", "animal"],                       # epoch ~200: coarse split
            ["tree", "flower", "bird", "fish"],        # epoch ~500: subtype split
            ["oak", "pine", "rose", "daisy",
             "canary", "robin", "salmon", "sunfish"],  # epoch ~500: leaf-level
        ]


# ── Three principles of connectionist learning ────────────────────────────────

class ConnectivistPrinciples:
    """Paper §"Three Principles of Connectionist Learning" — explicitly enumerated.

    1. Gradual, interleaved learning discovers structure in the domain.
    2. Rapid, focused learning on new information causes catastrophic interference.
    3. Gradual, interleaved incorporation of new material avoids interference.

    These three principles jointly answer the two "key questions" (§"Key Questions"):
      Q1: Why does the hippocampus exist at all?
          → To buffer new episodes so neocortex need not learn them rapidly
            (which would trigger principle 2 and destroy existing structure).
      Q2: Why does consolidation take years?
          → Because interleaved replay (principle 3) is intrinsically slow;
            the idiosyncratic content of episodes races against hippocampal decay.
    """
    @staticmethod
    def principle_1_structure_extraction() -> str:
        return (
            "Connection weights capturing domain structure emerge from gradual, "
            "interleaved exposure to the full ensemble of examples."
        )

    @staticmethod
    def principle_2_catastrophic_interference() -> str:
        return (
            "Rapid focused learning of new associations in a pre-trained network "
            "overwrites existing weights, obliterating previously learned associations."
        )

    @staticmethod
    def principle_3_interleaved_incorporation() -> str:
        return (
            "New material can be incorporated without interference if each presentation "
            "is interleaved with ongoing exposure to existing corpus exemplars."
        )


# ── Long-term potentiation as synaptic plasticity mechanism ───────────────────

@dataclass
class LTPSynapse:
    """Associative long-term potentiation (LTP) in hippocampal synapses
    (§"Evidence and Comment", citing Bliss & Lømo 1973 and many subsequent studies).
    LTP is the candidate biological mechanism for rapid hippocampal encoding.

    Key properties modeled here:
    - Associativity: requires near-synchronous pre- AND postsynaptic activity.
    - NMDA-receptor gate: conjunction of transmitter release + postsynaptic depolarisation
      (Wigstrom et al. 1986; Morris et al. 1986 NMDA-blocker spatial-learning results).
    - Duration: days to weeks depending on induction intensity.
    """
    weight: float = 0.0
    ltp_duration_days: float = 7.0   # from Abraham & Otani 1991; Barnes 1979

    def update(
        self,
        presynaptic_active: bool,
        postsynaptic_depolarised: bool,
        nmda_blocked: bool = False,
    ) -> float:
        """Δw: weight change under associative LTP rule.
        NMDA block prevents potentiation even with coincident activity."""
        if presynaptic_active and postsynaptic_depolarised and not nmda_blocked:
            delta = 0.1  # qualitative; real magnitude depends on stimulation parameters
        else:
            delta = 0.0
        self.weight = min(self.weight + delta, 1.0)
        return self.weight


# ── Off-line reinstatement (sleep replay) ─────────────────────────────────────

@dataclass
class SharpWaveReplay:
    """Hippocampal sharp waves during slow-wave sleep (Buzsáki 1989; Wilson &
    McNaughton 1994a §"Reinstatement of hippocampal memories").
    Sharp waves are ~100 ms bursts of quasi-synchronous high-frequency firing in CA3
    that propagate to CA1 and then to the entorhinal cortex, providing a potential
    channel for driving reinstatement in the neocortical system."""
    duration_ms: float = 100.0   # from Buzsáki 1989

    def replay_episode(
        self,
        hippocampal_trace: np.ndarray,
        hippocampus: HippocampalSystem,
    ) -> np.ndarray | None:
        """Pattern-complete the stored trace and return the reinstated neocortical
        pattern.  Wilson & McNaughton (1994b) found that cross-correlations among
        CA1 neurons during exploration are preserved in subsequent sharp-wave
        activity — direct evidence for memory trace reactivation."""
        return hippocampus.reinstate(hippocampal_trace)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_neocortical_slow_update() -> None:
    """Illustrates that a small learning rate (ε ≪ 1) is essential for the neocortex
    to extract population-level statistics rather than overfit a single sample."""
    rng = np.random.default_rng(0)
    system = NeocorticalSystem(weights=rng.standard_normal((4, 4)), learning_rate=0.01)
    inp = rng.standard_normal(4)
    tgt = rng.standard_normal(4)
    w_before = system.weights.copy()
    system.update(inp, tgt)
    delta = np.abs(system.weights - w_before).max()
    assert delta < 0.5, "Small lr should produce small per-step weight change"


def test_example_hippocampal_one_shot_encode() -> None:
    """Illustrates rapid one-shot encoding into the hippocampus: a single call stores
    the trace, and a noisy cue can partially recover it via pattern completion."""
    rng = np.random.default_rng(1)
    hpc = HippocampalSystem()
    pattern = rng.standard_normal(16)
    idx = hpc.encode(pattern)
    cue = pattern + rng.standard_normal(16) * 0.1   # slightly noisy cue
    reinstated = hpc.reinstate(cue, threshold=0.5)
    assert reinstated is not None, "High-similarity cue should complete to stored trace"
    _ = idx  # suppress unused-variable warning


def test_example_lesion_produces_retrograde_amnesia() -> None:
    """Illustrates temporally graded retrograde amnesia: items encoded long ago have
    higher neocortical strength; a lesion destroys only the hippocampal component."""
    model = RetrogradeAmnesiaModel(consolidation_rate=0.02, hippocampal_decay=0.1)
    remote_days  = 100.0   # well-consolidated into neocortex
    recent_days  = 1.0     # barely consolidated

    remote_intact  = model.predicted_performance(remote_days,  lesioned=False)
    remote_lesion  = model.predicted_performance(remote_days,  lesioned=True)
    recent_intact  = model.predicted_performance(recent_days,  lesioned=False)
    recent_lesion  = model.predicted_performance(recent_days,  lesioned=True)

    # Remote memory should be relatively spared by lesion
    remote_drop = remote_intact - remote_lesion
    recent_drop = recent_intact - recent_lesion
    assert recent_drop > remote_drop, (
        "Lesion should impair recent memories more than remote ones "
        "(temporally graded retrograde amnesia)"
    )


def test_example_catastrophic_interference_vs_interleaved() -> None:
    """Demonstrates that focused (rapid) learning destroys prior associations while
    interleaved learning preserves them — core of the CLS argument.

    We compare two regimes directly:
    - Focused:     train AB to high performance, then train AC alone; AB collapses.
    - Interleaved: train AB, then train AC *interleaved* with AB; AB is preserved.
    """
    rng = np.random.default_rng(2)
    n = 8
    lr = 0.3

    ab_pairs = [(rng.standard_normal(n), rng.standard_normal(n)) for _ in range(4)]
    ac_pairs = [(inp, rng.standard_normal(n)) for inp, _ in ab_pairs]

    def train(
        w: np.ndarray,
        pairs: list[tuple[np.ndarray, np.ndarray]],
        n_steps: int,
    ) -> np.ndarray:
        w = w.copy()
        cycle = pairs * (n_steps // len(pairs) + 1)
        for inp, tgt in cycle[:n_steps]:
            w += lr * np.outer(inp, tgt - inp @ w)
        return w

    def recall(w: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
        return sum(
            float(np.argmax(inp @ w) == np.argmax(tgt)) for inp, tgt in pairs
        ) / len(pairs)

    # Train AB to reasonable performance
    w0 = np.zeros((n, n))
    w_ab = train(w0, ab_pairs, n_steps=200)

    # Focused: overwrite with AC only
    w_focused = train(w_ab, ac_pairs, n_steps=200)
    focused_ab_recall = recall(w_focused, ab_pairs)

    # Interleaved: mix AB and AC together
    mixed = ab_pairs + ac_pairs
    w_interleaved = train(w_ab, mixed, n_steps=200)
    interleaved_ab_recall = recall(w_interleaved, ab_pairs)

    assert interleaved_ab_recall >= focused_ab_recall, (
        "Interleaved training should preserve more AB recall than focused AC overwriting"
    )


def test_example_progressive_concept_differentiation() -> None:
    """Illustrates the coarse-to-fine ordering of concept differentiation in the
    Rumelhart (1990) semantic network, mirroring Keil (1979) predicability trees."""
    net = SemanticNetwork()
    for name in ["oak", "pine", "rose", "daisy", "canary", "robin", "salmon", "sunfish"]:
        net.add_concept(name)

    stages = net.progressive_differentiation_order()
    assert stages[0] == ["plant", "animal"], "Coarsest distinction should appear first"
    assert len(stages) == 3


def test_example_sharp_wave_replay() -> None:
    """Illustrates off-line hippocampal replay mechanism posited to drive
    neocortical consolidation during slow-wave sleep."""
    rng = np.random.default_rng(3)
    hpc = HippocampalSystem()
    replay = SharpWaveReplay()

    episode = rng.standard_normal(16)
    hpc.encode(episode)

    result = replay.replay_episode(episode, hpc)
    assert result is not None, "Sharp-wave replay should reinstate a stored trace"


def test_example_ltp_nmda_gate() -> None:
    """Illustrates that LTP requires coincident pre- and postsynaptic activity AND
    an intact NMDA receptor — blocking NMDA prevents potentiation (Morris et al. 1986)."""
    syn = LTPSynapse()
    w_before = syn.weight
    # Coincident activity but NMDA blocked → no potentiation
    syn.update(presynaptic_active=True, postsynaptic_depolarised=True, nmda_blocked=True)
    assert syn.weight == w_before, "NMDA block should prevent LTP"
    # Coincident activity, NMDA intact → potentiation
    syn.update(presynaptic_active=True, postsynaptic_depolarised=True, nmda_blocked=False)
    assert syn.weight > w_before, "Coincident activity with intact NMDA should increase weight"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Rumelhart (1990) network simulation — requires full backprop over the
#            living-things proposition corpus; too much scaffolding for a learning artifact
# uncovered: Linsker (1986) center-surround receptive-field emergence — involves a
#            multi-layer Hebbian model; the covariance learning rule is illustrated above,
#            which captures the key principle
# uncovered: biological plausibility arguments for backprop (Hinton & McClelland 1988,
#            contrastive Hebbian learning) — primarily a mathematical/algorithmic argument
#            that does not gain clarity from code
# uncovered: retrograde amnesia simulation curve fits (Figure 14, Table 1 parameters) —
#            the model class above captures the functional form; fitting to empirical data
#            requires the actual rat/primate/human datasets which are not available
# uncovered: quasi-regularity analysis (spelling-sound correspondences, exception words) —
#            cited as evidence for the general principle; not the paper's primary
#            contribution; would require a separate reading/phonology corpus
# uncovered: general discussion comparisons with Marr (1971), Squire et al. (1984),
#            O'Keefe & Nadel (1978), N.J. Cohen & Eichenbaum (1993) — these are
#            theoretical contrasts, not computational structures amenable to code
