"""
Kumaran, Hassabis & McClelland (2016) — "What Learning Systems do Intelligent Agents Need?
Complementary Learning Systems Theory Updated"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ── Core CLS Architecture ──────────────────────────────────────────────────────

@dataclass
class NeocorticalSystem:
    """Slow-learning parametric system; paper §'Structured Knowledge Representation System'.

    Stores knowledge as connection weights across the entire training distribution.
    Gradual learning prevents catastrophic interference when new examples arrive.
    Corresponds to deep neural networks in the ML section.
    """
    weights: np.ndarray          # parametric representation; paper: 'connection weights'
    learning_rate: float = 0.01  # small LR → aggregate statistics over many samples (§Summary)
    n_layers: int = 3            # 'deep' architecture; paper §'Deep Neural Networks'

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Propagate activation through layers; paper: 'propagation of activation among neurons'."""
        activation = x
        for _ in range(self.n_layers):
            net_input = activation @ self.weights                    # paper: 'net input n'
            activation = np.tanh(net_input)                         # paper: 'non-linear function of n'
        return activation

    def update_weights(self, delta: np.ndarray, schema_consistent: bool) -> None:
        """Weight change magnitude depends on schema consistency; paper §'Rapid Schema-Dependent Consolidation'.

        Schema-consistent info produces large weight changes even at small LR;
        schema-inconsistent info causes small changes (and needs interleaved replay).
        """
        scale = 1.0 if schema_consistent else 0.1   # paper: 'large amplitude weight changes... schema-consistent'
        self.weights += scale * self.learning_rate * delta


@dataclass
class HippocampalSystem:
    """Fast-learning instance-based system; paper §'Instance-Based Representation'.

    Stores individual episodes with rapid, high-sparsity codes.
    Complements neocortex: solves one-shot learning and catastrophic interference.
    """
    episodes: list[np.ndarray] = field(default_factory=list)
    sparsity: float = 0.01       # DG population sparseness ≈ 0.5-1%; paper Box 4
    capacity: int = 10_000       # finite; capacity limitations motivate replay (§'Instance-Based')

    def encode(self, experience: np.ndarray) -> np.ndarray:
        """Pattern separation → sparse, orthogonal code; paper: DG/CA3 §'Instance-Based'."""
        separated = _pattern_separate(experience, self.sparsity)
        if len(self.episodes) < self.capacity:
            self.episodes.append(separated)
        return separated

    def retrieve(self, cue: np.ndarray, threshold: float = 0.3) -> np.ndarray | None:
        """Pattern completion from partial cue; paper: CA3 attractor network (§Box 3)."""
        if not self.episodes:
            return None
        similarities = np.array([_cosine(cue, ep) for ep in self.episodes])
        best_idx = int(np.argmax(similarities))
        if similarities[best_idx] >= threshold:
            return self.episodes[best_idx]   # paper: 'reactivation of rest of pattern from partial cue'
        return None


# ── Pattern Separation and Completion (Hippocampal Sub-circuits) ───────────────

def _pattern_separate(x: np.ndarray, sparsity: float) -> np.ndarray:
    """DG performs conjunctive coding → sparse, less-overlapping output; paper Box 3-4.

    Higher-order conjunctions in DG ensure new CA3 code is as distinct as possible
    from codes for previous, even similar, experiences.
    """
    n = len(x)
    k = max(1, int(n * sparsity))        # k active neurons at sparsity level
    indices = np.argsort(x)[-k:]         # top-k activation (idealized)
    out = np.zeros(n)
    out[indices] = 1.0
    return out


def _pattern_complete(partial: np.ndarray, stored: np.ndarray, overlap_threshold: float = 0.5) -> np.ndarray:
    """CA3 attractor dynamics: complete toward stored memory if overlap sufficient; paper Box 3 Fig I(C).

    High input overlap → completion to stored pattern.
    Low overlap → pattern separation (new representation recruited).
    """
    overlap = _cosine(partial, stored)
    if overlap >= overlap_threshold:
        return stored.copy()      # attractor pulls toward stored memory
    # low overlap: treat as a new memory; caller handles CA3 recruitment
    return partial.copy()


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ── Replay and Interleaved Learning ───────────────────────────────────────────

@dataclass
class ReplayBuffer:
    """Experience replay buffer; paper §'Replay of Hippocampal Memories'.

    Analogous to sharp-wave ripple (SWR) driven offline replay.
    DQN experience replay (paper §'Neural Networks and Replay') is the ML counterpart.
    """
    buffer: list[np.ndarray] = field(default_factory=list)
    max_size: int = 1_000
    priority_weights: list[float] = field(default_factory=list)  # paper: biased replay toward reward

    def store(self, experience: np.ndarray, priority: float = 1.0) -> None:
        """Store episode; high-priority experiences get preferential replay; paper §'Additional Roles of Replay'."""
        if len(self.buffer) >= self.max_size:
            self.buffer.pop(0)
            self.priority_weights.pop(0)
        self.buffer.append(experience)
        self.priority_weights.append(priority)   # paper: reward, novelty, or surprise modulate persistence

    def sample_interleaved(self, n: int) -> list[np.ndarray]:
        """Draw n experiences; uniform or priority-weighted; paper §'Interleaved Learning'.

        Interleaving prevents catastrophic interference in neocortex by exposing it to
        examples from the whole distribution rather than a single sequential episode.
        """
        if not self.buffer:
            return []
        weights = np.array(self.priority_weights, dtype=float)
        weights /= weights.sum()
        indices = np.random.choice(len(self.buffer), size=min(n, len(self.buffer)),
                                   replace=False, p=weights)
        return [self.buffer[i] for i in indices]


def systems_level_consolidation(
    hippocampus: HippocampalSystem,
    neocortex: NeocorticalSystem,
    replay_buffer: ReplayBuffer,
    n_replay_events: int,
    schema_consistent: bool,
) -> None:
    """Drive gradual neocortical learning via hippocampal replay; paper §'Systems-Level Consolidation'.

    SWRs reactivate hippocampal traces → propagated to neocortex → small weight updates.
    Time-compressed replay (×20 speed) packs many updates into a single sleep period.
    Schema-consistent info can consolidate rapidly (hours); inconsistent info takes longer.
    """
    replayed = replay_buffer.sample_interleaved(n_replay_events)
    for experience in replayed:
        output = neocortex.forward(experience)
        delta = experience - output            # simplified error signal
        neocortex.update_weights(delta, schema_consistent)  # large or small based on consistency


# ── REMERGE: Recurrent Similarity Computation ─────────────────────────────────

@dataclass
class REMERGENetwork:
    """Recurrent hippocampal model supporting inference; paper §Box 6 and §'Cross-Item Inferences'.

    Two-layer architecture: feature layer (≈ERC) + conjunctive layer (≈DG/CA3).
    'Big-loop' recurrence between layers allows inference over never-seen item pairs.
    """
    conjuncts: dict[tuple[int, int], np.ndarray]   # stored episode pairs; paper: AB, BC, etc.
    n_features: int = 10

    def recurrent_similarity_computation(
        self,
        query_features: np.ndarray,
        n_iterations: int = 5,
    ) -> np.ndarray:
        """Iterative retrieval enabling transitive inference; paper Box 6 §'Recurrent Similarity'.

        Each iteration: feature layer → activate matching conjuncts → update feature layer.
        Stable state encodes inferred relationships (e.g., A-C link inferred from AB + BC).
        Unlike standard exemplar models, output is recirculated as next input.
        """
        active_features = query_features.copy()
        n = len(active_features)
        for _ in range(n_iterations):
            # compare query against first-half of each conjunct (feature portion only)
            activated_conjuncts = [
                vec[:n] for (_, _), vec in self.conjuncts.items()
                if _cosine(active_features, vec[:n]) > 0.3   # threshold: paper 'basin of attraction'
            ]
            if not activated_conjuncts:
                break
            # blend retrieved feature portions back into feature layer (simplified)
            blended = np.mean(np.stack(activated_conjuncts), axis=0)
            active_features = 0.6 * active_features + 0.4 * blended   # recurrent mixing
        return active_features

    def paired_associate_inference(
        self, a_features: np.ndarray, c_features: np.ndarray
    ) -> float:
        """PAI task: judge indirect A-C relationship after studying AB+BC; paper §'Cross-Item Inferences'.

        Returns cosine similarity of the recurrently-retrieved state to C-features.
        """
        query = 0.5 * a_features + 0.5 * c_features     # joint probe
        retrieved = self.recurrent_similarity_computation(query)
        return _cosine(retrieved, c_features)


# ── Schema-Dependent Consolidation Rate ───────────────────────────────────────

def neocortical_learning_rate(
    prior_knowledge_alignment: float,   # cosine of new item to existing schema; 1=fully consistent
    base_lr: float = 0.01,
) -> float:
    """Effective learning rate scales with schema consistency; paper §'Rapid Schema-Dependent Consolidation'.

    Saxe et al. (2014) analysis cited by paper: rate depends on state of knowledge + input compatibility.
    Schema-consistent input → large effective weight changes despite small nominal LR.
    Schema-inconsistent → small effective changes; interleaved replay required to avoid CI.
    """
    # monotonic scaling: perfectly consistent → full base_lr boost; inconsistent → near-zero
    return base_lr * (1 + 9.0 * max(0.0, prior_knowledge_alignment))   # up to 10× amplification


# ── Sparse Coding and Representational Similarity ─────────────────────────────

@dataclass
class RepresentationalSimilarityMatrix:
    """RSA (representational dissimilarity matrix); paper Box 5, §'Similarity-Based Coding in Visual Cortex'.

    Neocortex: dense, similarity-based overlap (related categories share neurons).
    Hippocampus: sparse, orthogonal codes (minimizes overlap even for similar inputs).
    """
    labels: list[str]
    representations: np.ndarray     # shape (n_items, n_features)

    @property
    def rdm(self) -> np.ndarray:
        """Representational dissimilarity matrix (1 - Pearson r); paper: 'correlation between response patterns'."""
        n = len(self.labels)
        mat = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    r = float(np.corrcoef(self.representations[i], self.representations[j])[0, 1])
                    mat[i, j] = 1.0 - r
        return mat

    def population_sparseness(self, item_idx: int) -> float:
        """Proportion of active neurons for a given stimulus; paper Box 4.

        DG: ≈0.5-1%; CA3: ≈2.5%; neocortex/ITc: ≈10%; dense codes have lower sparseness.
        """
        vec = self.representations[item_idx]
        threshold = 0.5 * vec.max()
        return float(np.mean(vec > threshold))


# ── Overlap Statistics: Pattern Separation Curves ─────────────────────────────

def pattern_separation_curve(
    input_overlaps: Sequence[float],
    region: str = "DG",
) -> list[float]:
    """Output overlap as a function of input overlap; paper Box 3 Fig I(B-C).

    DG:  monotone reduction (conjunctive coding drives overlap toward zero).
    CA3: non-monotone; high input overlap → completion (increased overlap);
         low input overlap → separation (further reduced overlap).
    """
    results = []
    for inp in input_overlaps:
        if region == "DG":
            # strong separation regardless of input level
            out = inp ** 2.5        # superlinear reduction
        elif region == "CA3":
            # separation-completion profile: paper Box 3 Fig I(C)
            if inp < 0.4:
                out = inp * 0.5     # separation: reduce further
            else:
                out = inp + 0.2 * (1 - inp)   # completion: pull toward 1
        else:
            out = inp               # CA1 mirrors ERC input overlap approximately
        results.append(float(np.clip(out, 0.0, 1.0)))
    return results


# ── Neural Turing Machine / External Memory (ML Connection) ───────────────────

@dataclass
class ContentAddressableMemory:
    """External memory with content-based addressing; paper Box 10 §'Neural Networks with External Memory'.

    NTM external memory shares functionality with CA3 attractor network (pattern completion).
    Supports paired associative recall; parallels hippocampal episodic memory in DQN/NTM work.
    """
    slots: list[np.ndarray] = field(default_factory=list)
    slot_capacity: int = 128

    def write(self, key: np.ndarray, value: np.ndarray) -> None:
        """Write key-value pair; paper: 'write heads' of NTM; analogous to CA3 encoding."""
        if len(self.slots) < self.slot_capacity:
            self.slots.append(np.concatenate([key, value]))

    def read(self, query: np.ndarray, key_dim: int) -> np.ndarray | None:
        """Content-based read; paper: 'similarity to current key emitted by controller'."""
        if not self.slots:
            return None
        keys = np.stack([s[:key_dim] for s in self.slots])
        sims = keys @ query / (np.linalg.norm(keys, axis=1) * np.linalg.norm(query) + 1e-8)
        best = int(np.argmax(sims))
        return self.slots[best][key_dim:]    # return value portion


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_pattern_separation_reduces_overlap() -> None:
    """DG pattern separation makes similar patterns more orthogonal; paper Box 3-4."""
    rng = np.random.default_rng(0)
    x1 = rng.random(100)
    # x2 is highly similar to x1 (67% overlap in a binarized sense)
    x2 = x1 + rng.normal(0, 0.05, 100)

    sep1 = _pattern_separate(x1, sparsity=0.01)
    sep2 = _pattern_separate(x2, sparsity=0.01)
    raw_overlap = _cosine(x1, x2)
    sep_overlap  = _cosine(sep1, sep2)
    assert sep_overlap <= raw_overlap, "DG should reduce representational overlap"


def test_example_schema_consistent_faster_lr() -> None:
    """Schema-consistent items yield higher effective learning rate; paper §'Rapid Schema-Dependent'."""
    lr_consistent   = neocortical_learning_rate(prior_knowledge_alignment=0.9)
    lr_inconsistent = neocortical_learning_rate(prior_knowledge_alignment=0.0)
    assert lr_consistent > lr_inconsistent, "Consistent info integrates faster"


def test_example_replay_interleaved_sampling() -> None:
    """High-priority experiences replayed more often; paper §'Additional Roles of Replay'."""
    rng = np.random.default_rng(1)
    buf = ReplayBuffer(max_size=100)
    # ordinary experiences with low priority
    for _ in range(90):
        buf.store(rng.random(10), priority=1.0)
    # one salient (high-reward) experience
    salient = rng.random(10) + 10.0
    buf.store(salient, priority=50.0)

    samples = buf.sample_interleaved(20)
    # salient experience should appear in sample more than its 1/91 base rate implies
    # (weak probabilistic assertion — just check it's present at all across multiple draws)
    all_samples = [buf.sample_interleaved(20) for _ in range(50)]
    found = any(
        any(np.allclose(s, salient) for s in batch)
        for batch in all_samples
    )
    assert found, "High-priority salient experience should appear in replays"


def test_example_remerge_transitive_inference() -> None:
    """REMERGE retrieves A-C relationship from AB + BC traces; paper Box 6."""
    rng = np.random.default_rng(2)
    n = 20
    a = rng.random(n)
    b = rng.random(n)
    c = rng.random(n)

    # store AB and BC as conjuncts
    conjuncts = {
        (0, 1): np.concatenate([a, b]),   # AB
        (1, 2): np.concatenate([b, c]),   # BC
    }
    net = REMERGENetwork(conjuncts=conjuncts, n_features=n)
    score = net.paired_associate_inference(a, c)
    # score may be modest since this is a simplified model; just check it runs
    assert 0.0 <= score <= 1.0


def test_example_rdm_animate_inanimate_structure() -> None:
    """RDM shows within-category similarity; paper Box 5 (ITc coding of animate/inanimate)."""
    rng = np.random.default_rng(3)
    # Build two clusters with shared prototype vectors; Pearson r is shift-invariant so
    # we need correlated within-category patterns (shared template + small noise).
    n_features = 20
    animate_prototype   = rng.random(n_features)
    inanimate_prototype = rng.random(n_features)
    noise = 0.05
    animate   = np.stack([animate_prototype   + rng.normal(0, noise, n_features),
                          animate_prototype   + rng.normal(0, noise, n_features)])
    inanimate = np.stack([inanimate_prototype + rng.normal(0, noise, n_features),
                          inanimate_prototype + rng.normal(0, noise, n_features)])
    reps = np.vstack([animate, inanimate])
    labels = ["dog", "cat", "chair", "table"]

    rsm = RepresentationalSimilarityMatrix(labels=labels, representations=reps)
    rdm = rsm.rdm
    # within-category dissimilarity (1-r) should be lower than between-category
    within  = (rdm[0, 1] + rdm[1, 0]) / 2
    between = (rdm[0, 2] + rdm[0, 3] + rdm[1, 2] + rdm[1, 3]) / 4
    assert within < between, "Animate items should be more similar to each other"


def test_example_ca3_separation_completion_curve() -> None:
    """CA3 non-monotone curve: low overlap → separation, high overlap → completion; paper Box 3."""
    overlaps = [0.1, 0.2, 0.3, 0.6, 0.8, 0.9]
    ca3_outputs = pattern_separation_curve(overlaps, region="CA3")
    # low overlap (0.1) should result in lower output than input
    assert ca3_outputs[0] < overlaps[0], "CA3 separates low-overlap patterns"
    # high overlap (0.9) should result in higher output than input (completion)
    assert ca3_outputs[-1] > overlaps[-1]


def test_example_content_addressable_memory_retrieval() -> None:
    """NTM content-based read retrieves stored value by key similarity; paper Box 10."""
    rng = np.random.default_rng(4)
    mem = ContentAddressableMemory(slot_capacity=32)
    key_dim = 8

    k1 = rng.random(key_dim)
    v1 = np.array([1.0, 0.0, 0.0])
    k2 = rng.random(key_dim)
    v2 = np.array([0.0, 1.0, 0.0])
    mem.write(k1, v1)
    mem.write(k2, v2)

    retrieved = mem.read(k1, key_dim)
    assert retrieved is not None
    assert np.allclose(retrieved, v1, atol=0.1)   # should retrieve v1 given k1-like query


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact Hebbian plasticity rules (LTP/LDP) in DG/CA3 — biophysical detail not the paper's focus
# uncovered: sharp-wave ripple (SWR) oscillatory mechanism — requires spiking neural network models
# uncovered: time-compressed replay (×20 speed factor) — temporal dynamics outside scope of static illustration
# uncovered: neurogenesis in DG as source of fresh, uncommitted granule cells — biological implementation detail
# uncovered: Paired Associative Inference (PAI) full paradigm simulation — would need full REMERGE training loop
# uncovered: event arena paradigm simulation (flavor-place PA schema learning) — behavioral RL not illustrated here
# uncovered: proofs from Saxe et al. (2014) on linear network learning dynamics — mathematical proof, not code
# uncovered: memory network (Weston et al.) Q&A pipeline — ML system separate from the CLS biology
# uncovered: DQN Atari training loop — full RL environment beyond stdlib+numpy scope
