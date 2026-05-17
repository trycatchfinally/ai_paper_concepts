"""
Mu & Goodman (2021) – "Emergent Communication of Generalizations"
NeurIPS 2021.

NOTE: Learning artifact. Illustrates key ideas in runnable, typed Python.
No neural network training — all structures are simplified stand-ins that
make the math legible.
"""
# fmt: off

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Sequence


# ── 1. Core game structures ──────────────────────────────────────────────────

class Shape(NamedTuple):
    """A ShapeWorld object described by two primitive features."""
    color: str   # e.g. "red", "blue", "green"
    shape: str   # e.g. "triangle", "square", "circle"

# A concept is a boolean predicate over shapes.
Concept = Callable[[Shape], bool]

@dataclass
class CommunicationGame:
    """
    Generic Lewis-style communication game G = (c, X_T, Y_T, X_S, Y_S).

    Teacher sees X_T with labels Y_T and sends message m.
    Student sees X_S with labels Y_S and must predict them from m.

    Three variants:
      reference – X_T == X_S, single repeated target
      setref    – X_T == X_S, multiple targets encoding one concept
      concept   – X_T != X_S, each agent sees *different* exemplars
    """
    concept: Concept
    teacher_inputs: list[Shape]
    student_inputs: list[Shape]

    def teacher_labels(self) -> list[int]:
        return [int(self.concept(x)) for x in self.teacher_inputs]

    def student_labels(self) -> list[int]:
        return [int(self.concept(x)) for x in self.student_inputs]

    @property
    def teacher_targets(self) -> list[Shape]:
        return [x for x in self.teacher_inputs if self.concept(x)]

    @property
    def teacher_distractors(self) -> list[Shape]:
        return [x for x in self.teacher_inputs if not self.concept(x)]


def make_reference_game(target: Shape, distractors: list[Shape]) -> CommunicationGame:
    """Reference game: single (repeated) target, shared context."""
    inputs = [target] + distractors

    def is_target(s: Shape) -> bool:
        return s == target

    return CommunicationGame(
        concept=is_target,
        teacher_inputs=inputs,
        student_inputs=inputs,
    )


def make_setref_game(
    concept: Concept,
    shared_pool: list[Shape],
    n_targets: int = 3,
) -> CommunicationGame:
    """Set-reference game: multiple targets sharing a concept, same inputs."""
    targets = [s for s in shared_pool if concept(s)][:n_targets]
    distractors = [s for s in shared_pool if not concept(s)][:n_targets]
    inputs = targets + distractors
    return CommunicationGame(
        concept=concept,
        teacher_inputs=inputs,
        student_inputs=inputs,
    )


def make_concept_game(
    concept: Concept,
    teacher_pool: list[Shape],
    student_pool: list[Shape],
    n_targets: int = 3,
) -> CommunicationGame:
    """Concept game: teacher and student see *different* exemplars of concept."""
    t_in = [s for s in teacher_pool if concept(s)][:n_targets] + \
           [s for s in teacher_pool if not concept(s)][:n_targets]
    s_in = [s for s in student_pool if concept(s)][:n_targets] + \
           [s for s in student_pool if not concept(s)][:n_targets]
    return CommunicationGame(
        concept=concept,
        teacher_inputs=t_in,
        student_inputs=s_in,
    )


def test_example_game_variants() -> None:
    """Illustrates how the three game types differ in context sharing."""
    all_shapes = [
        Shape("red", "triangle"), Shape("red", "square"),
        Shape("blue", "triangle"), Shape("blue", "square"),
        Shape("green", "circle"), Shape("green", "square"),
    ]

    red_concept: Concept = lambda s: s.color == "red"

    # Reference: single target, shared pool
    ref = make_reference_game(Shape("red", "triangle"), all_shapes[2:])
    assert ref.teacher_inputs == ref.student_inputs
    assert sum(ref.teacher_labels()) == 1, "exactly one target in reference game"

    # Setref: multiple targets sharing concept, same pool
    setref = make_setref_game(red_concept, all_shapes)
    assert setref.teacher_inputs == setref.student_inputs
    assert sum(setref.teacher_labels()) >= 1

    # Concept: different exemplars per agent
    pool_a = all_shapes[:4]
    pool_b = all_shapes[2:]
    concept_game = make_concept_game(red_concept, pool_a, pool_b)
    assert concept_game.teacher_inputs != concept_game.student_inputs, \
        "concept game agents see different inputs"


# ── 2. Teacher architecture: prototype embedding ──────────────────────────────

@dataclass
class PrototypeEmbedding:
    """
    Teacher encodes targets and distractors as *prototype* embeddings —
    the mean of their feature vectors (Snell et al., 2017).

    x_+ = mean({ f(x) : x in targets })
    x_- = mean({ f(x) : x in distractors })

    This is the key set-aggregation step that lets the teacher generalize
    across multiple exemplars rather than memorizing individual features.
    """
    target_proto: tuple[float, ...]
    distractor_proto: tuple[float, ...]

    @classmethod
    def from_game(
        cls,
        game: CommunicationGame,
        feature_fn: Callable[[Shape], tuple[float, ...]],
    ) -> PrototypeEmbedding:
        targets = game.teacher_targets
        distractors = game.teacher_distractors
        assert targets and distractors, "need both targets and distractors"

        def mean_vec(shapes: list[Shape]) -> tuple[float, ...]:
            vecs = [feature_fn(s) for s in shapes]
            n = len(vecs)
            return tuple(sum(v[i] for v in vecs) / n for i in range(len(vecs[0])))

        return cls(
            target_proto=mean_vec(targets),
            distractor_proto=mean_vec(distractors),
        )


def shape_to_one_hot(s: Shape) -> tuple[float, ...]:
    """Minimal two-hot feature vector: [color_idx, shape_idx] as floats."""
    colors = ["red", "blue", "green", "yellow", "white", "gray"]
    shapes = ["triangle", "square", "circle", "ellipse", "rectangle"]
    vec = [0.0] * (len(colors) + len(shapes))
    if s.color in colors:
        vec[colors.index(s.color)] = 1.0
    if s.shape in shapes:
        vec[len(colors) + shapes.index(s.shape)] = 1.0
    return tuple(vec)


def test_example_prototype_embedding() -> None:
    """Prototype of 'red' shapes should have high weight on red color index."""
    red_shapes = [Shape("red", "triangle"), Shape("red", "square")]
    blue_shapes = [Shape("blue", "circle")]

    pool = red_shapes + blue_shapes
    red_concept: Concept = lambda s: s.color == "red"
    game = make_setref_game(red_concept, pool, n_targets=2)

    proto = PrototypeEmbedding.from_game(game, shape_to_one_hot)

    # red is index 0; prototype of red targets should be 1.0 there
    assert proto.target_proto[0] == 1.0, "target prototype captures red"
    assert proto.distractor_proto[0] == 0.0, "distractor prototype not red"


# ── 3. Language systematicity metrics ────────────────────────────────────────

Message = tuple[str, ...]  # sequence of discrete tokens

def conditional_entropy(
    messages_by_concept: dict[str, list[Message]],
) -> float:
    """
    H(M | C) — average entropy of message distribution per concept.
    Lower = more consistent language per concept.

    Reference games produce high H(M|C): the same target elicits many
    different messages. Concept/setref games reduce it substantially.
    """
    total = 0.0
    n_concepts = len(messages_by_concept)
    for messages in messages_by_concept.values():
        counts: dict[Message, int] = {}
        for m in messages:
            counts[m] = counts.get(m, 0) + 1
        n = len(messages)
        h = -sum((c / n) * math.log2(c / n) for c in counts.values())
        total += h
    return total / n_concepts if n_concepts else 0.0


def edit_distance(a: Message, b: Message) -> int:
    """Levenshtein distance between two token sequences."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev[j - 1] + cost)
    return dp[n]


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation between two equal-length lists."""
    n = len(xs)
    assert n == len(ys) and n > 1

    def ranks(vals: list[float]) -> list[float]:
        sorted_vals = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        for rank, idx in enumerate(sorted_vals):
            r[idx] = float(rank + 1)
        return r

    rx, ry = ranks(xs), ranks(ys)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    num = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    den = math.sqrt(
        sum((rx[i] - mean_rx) ** 2 for i in range(n)) *
        sum((ry[i] - mean_ry) ** 2 for i in range(n))
    )
    return num / den if den != 0 else 0.0


def topographic_rho(
    concept_distances: list[float],
    message_distances: list[float],
) -> float:
    """
    Topographic ρ: Spearman correlation between pairwise concept distances
    and pairwise message (edit) distances.

    High ρ → teacher sends lexically similar messages for similar concepts.
    Paper finds concept/setref games yield higher ρ than reference games.
    """
    return spearman_rho(concept_distances, message_distances)


def test_example_systematicity_metrics() -> None:
    """
    Simulate systematic vs. unsystematic agents and verify metric behavior.
    """
    # Systematic agent: same concept → same message
    systematic: dict[str, list[Message]] = {
        "red":      [("d", "e", "e") for _ in range(10)],
        "triangle": [("a", "b", "c") for _ in range(10)],
    }
    # Chaotic agent: same concept → random messages each time
    random.seed(42)
    tokens = list("abcde")
    chaotic: dict[str, list[Message]] = {
        "red":      [tuple(random.choices(tokens, k=3)) for _ in range(10)],
        "triangle": [tuple(random.choices(tokens, k=3)) for _ in range(10)],
    }

    h_sys = conditional_entropy(systematic)
    h_chaos = conditional_entropy(chaotic)
    assert h_sys < h_chaos, "systematic agent has lower conditional entropy"
    assert h_sys == 0.0, "perfectly consistent agent has H(M|C) = 0"

    # Topographic ρ: similar concepts → similar messages
    concept_dists = [0.0, 1.0, 2.0]   # 3 pairs
    similar_msg_dists = [0.1, 0.9, 1.9]   # tracks concept dist
    random_msg_dists  = [1.9, 0.1, 0.9]   # uncorrelated

    rho_good = topographic_rho(concept_dists, similar_msg_dists)
    rho_bad  = topographic_rho(concept_dists, random_msg_dists)
    assert rho_good > rho_bad, "systematic language yields higher topographic ρ"


# ── 4. Hausdorff distance between concept extensions ─────────────────────────

FeatureVec = tuple[int, ...]  # boolean attribute vector

def hausdorff_distance(
    set_a: list[FeatureVec],
    set_b: list[FeatureVec],
) -> float:
    """
    Hausdorff distance between two sets of feature vectors using
    element-wise Hamming distance as the base metric.

    d_H(A, B) = max(sup_i d(a_i, B), sup_j d(b_j, A))

    Used as an extensional (set-membership) distance between concepts —
    complements the intensional (formula edit-distance) metric.
    """
    def hamming(u: FeatureVec, v: FeatureVec) -> int:
        return sum(a != b for a, b in zip(u, v))

    def point_to_set(p: FeatureVec, s: list[FeatureVec]) -> int:
        return min(hamming(p, q) for q in s)

    fwd = max(point_to_set(a, set_b) for a in set_a)
    bwd = max(point_to_set(b, set_a) for b in set_b)
    return float(max(fwd, bwd))


def test_example_hausdorff() -> None:
    """
    Hausdorff between two concept extensions measures how far apart their
    member sets are.  Three key properties verified below:

    1. Identical sets have distance 0.
    2. Two sets with a shared member have Hausdorff bounded by the distance
       of the non-shared member to that anchor.
    3. A set with no shared members and every element far away yields a
       larger Hausdorff than one with a shared member.

    Feature layout: [f0, f1, f2, f3, f4, f5, f6, f7]  (8-bit attribute vector)
    Designed so that concept A and B share an exact member (distance 0 for
    that pair), while concept C's members are all Hamming-4 away from A's.
    """
    # Concept A
    a0: FeatureVec = (1, 1, 0, 0, 0, 0, 0, 0)
    a1: FeatureVec = (1, 0, 1, 0, 0, 0, 0, 0)   # 2 bits from a0

    # Concept B: contains a0 exactly → distance bounded by a1↔a0 = 2
    b0: FeatureVec = (1, 1, 0, 0, 0, 0, 0, 0)   # == a0

    # Concept C: all members are 4 bits away from every member of A
    c0: FeatureVec = (0, 0, 0, 0, 1, 1, 0, 0)   # 4 bits from a0, 4 from a1
    c1: FeatureVec = (0, 0, 0, 0, 1, 0, 1, 0)   # 4 bits from a0, 4 from a1

    a_ext = [a0, a1]
    b_ext = [b0]
    c_ext = [c0, c1]

    d_ab = hausdorff_distance(a_ext, b_ext)
    d_ac = hausdorff_distance(a_ext, c_ext)

    assert d_ab == 2.0, f"a1 is 2 bits from the shared a0=b0; got {d_ab}"
    assert d_ac == 4.0, f"every c member is 4 bits from every a member; got {d_ac}"
    assert d_ac > d_ab, "concepts sharing a member are closer than disjoint ones"


# ── 5. ACRe: Approximate Compositional Reconstruction ────────────────────────

@dataclass
class ACReModel:
    """
    Simplified stand-in for the ACRe procedure (Section 5 of paper).

    Real ACRe trains small transformer LMs for each primitive concept,
    then trains seq2seq composition operators (AND, OR, NOT).

    Here we represent primitives as fixed message distributions and a
    composition operator as a lookup table to make the structure legible.

    Key idea: if the emergent language is compositional, a model that
    (1) learns primitive concept messages and
    (2) learns a composition operation over those messages
    can reconstruct *unseen* complex concept messages — beating random
    and closest-concept baselines.
    """
    # primitive_lm: concept_name → typical message
    primitive_lm: dict[str, Message]
    # composition_fn: learned AND operator over pairs of primitive messages
    and_operator: Callable[[Message, Message], Message]

    def reconstruct(self, concept_formula: str) -> Message:
        """
        Reconstruct a message for `concept_formula` using learned primitives
        and composition operators.

        Supported formulas: primitive names and "A AND B".
        """
        if " AND " in concept_formula:
            left, right = concept_formula.split(" AND ", 1)
            m_left  = self.reconstruct(left.strip())
            m_right = self.reconstruct(right.strip())
            return self.and_operator(m_left, m_right)
        return self.primitive_lm[concept_formula.strip()]


def _concatenate_and(m1: Message, m2: Message) -> Message:
    """
    Toy AND operator: concatenate the first token of each primitive message.
    Real ACRe uses a seq2seq transformer — this is illustrative only.
    """
    return m1[:1] + m2[:1] + ("e",)


def test_example_acre_compositionality() -> None:
    """
    Demonstrate ACRe generalizing AND composition to unseen concept pairs.

    Training primitives: red, triangle, blue, square.
    Training AND pairs: (red, triangle), (blue, square).
    Test (unseen): red AND square — ACRe must generalize.
    """
    primitive_messages: dict[str, Message] = {
        "red":      ("d", "e", "e"),
        "triangle": ("a", "b", "c"),
        "blue":     ("f", "g", "h"),
        "square":   ("i", "j", "k"),
    }

    model = ACReModel(
        primitive_lm=primitive_messages,
        and_operator=_concatenate_and,
    )

    # Seen composition
    seen = model.reconstruct("red AND triangle")
    assert seen == ("d", "a", "e"), f"unexpected seen reconstruction: {seen}"

    # Unseen composition — concept game agents trained on sets can generalize;
    # reference game agents typically cannot (Table 3 in paper).
    unseen = model.reconstruct("red AND square")
    assert unseen == ("d", "i", "e"), f"unexpected unseen reconstruction: {unseen}"

    # ACRe should be closer to teacher message than random baseline
    teacher_msg: Message = ("d", "i", "e")
    random_msg:  Message = ("x", "y", "z")
    d_acre   = edit_distance(unseen, teacher_msg)
    d_random = edit_distance(random_msg, teacher_msg)
    assert d_acre <= d_random, "ACRe should be at least as close as random"


# ── 6. Set size → systematicity relationship ──────────────────────────────────

def simulate_systematicity_vs_set_size(
    set_sizes: Sequence[int],
    rng_seed: int = 0,
) -> list[tuple[int, float]]:
    """
    Toy model of Figure 4 (paper): larger target sets → higher topographic ρ.

    With more exemplars per concept, the agent can no longer exploit
    low-level, spurious features of individual images, so it must learn
    concept-level abstractions — raising language systematicity.

    We simulate this as: more targets → lower noise in the communicated
    concept feature → higher message consistency.
    """
    rng = random.Random(rng_seed)
    results: list[tuple[int, float]] = []
    for n in set_sizes:
        # Larger n → less noise in message encoding
        noise = 1.0 / math.sqrt(n)
        # Build synthetic concept-distance / message-distance arrays
        concept_dists = [rng.random() for _ in range(20)]
        message_dists = [d + rng.gauss(0, noise) for d in concept_dists]
        rho = spearman_rho(concept_dists, message_dists)
        results.append((n, rho))
    return results


def test_example_set_size_effect() -> None:
    """
    Confirms the trend: larger set sizes produce higher topographic ρ.
    """
    sizes = [1, 2, 5, 10, 20]
    results = simulate_systematicity_vs_set_size(sizes)

    rhos = [rho for _, rho in results]
    # Average ρ in small-n regime vs large-n regime should improve
    small_n_avg = sum(rhos[:2]) / 2
    large_n_avg = sum(rhos[3:]) / 2
    assert large_n_avg > small_n_avg, \
        "larger set sizes should yield higher average topographic ρ"


# ── 7. Zero-shot cross-game generalization ────────────────────────────────────

@dataclass
class AgentCapability:
    """
    Summary of what a trained agent can do when evaluated zero-shot on a
    different game type (Table 2 in paper).

    Key finding:
    - setref/concept agents generalize TO reference games (learn generic lang)
    - reference agents fail to generalize TO setref/concept (learn spurious lang)
    """
    trained_on: str   # "reference", "setref", or "concept"
    # Map from eval game type → approximate accuracy (0–100)
    zero_shot_accuracy: dict[str, float]

    def can_generalize_to(self, game_type: str, threshold: float = 70.0) -> bool:
        return self.zero_shot_accuracy.get(game_type, 0.0) >= threshold


def test_example_cross_game_generalization() -> None:
    """
    Encodes Table 2 asymmetry: set-trained agents generalize; ref agents don't.
    """
    # Approximate numbers from Table 2 (ShapeWorld, accuracy column)
    ref_agent = AgentCapability(
        trained_on="reference",
        zero_shot_accuracy={
            "reference": 98.0,
            "setref":    56.0,   # near chance (50%)
            "concept":   50.0,   # chance
        },
    )
    setref_agent = AgentCapability(
        trained_on="setref",
        zero_shot_accuracy={
            "reference": 91.0,
            "setref":    90.0,
            "concept":   90.0,   # generalizes zero-shot
        },
    )

    # Reference agents cannot generalize to set-style games
    assert not ref_agent.can_generalize_to("setref"), \
        "reference agents use spurious features, fail on setref"
    assert not ref_agent.can_generalize_to("concept"), \
        "reference agents cannot generalize to concept games"

    # Set-trained agents generalize to reference games (systematic language)
    assert setref_agent.can_generalize_to("reference"), \
        "setref agents learn generic language usable for reference too"
    assert setref_agent.can_generalize_to("concept"), \
        "setref agents generalize to concept games (different agent inputs)"


# ── Uncovered ──
# - Actual neural teacher/student architectures (CNN + GRU encoder/decoder)
# - Gumbel-Softmax straight-through gradient trick for discrete communication
# - Full AMI (Adjusted Mutual Information) computation with hypergeometric baseline
# - ShapeWorld image generation and hard-negative sampling protocol
# - Caltech-UCSD Birds dataset loading and ResNet-18 visual encoder
# - Full transformer-based ACRe training loop (primitive LMs + seq2seq AND/OR/NOT)
# - Topographic ρ with Hausdorff concept distance (only edit distance shown)
# - Iterated / channel-size ablation experiments (Appendix)
# - Mutual-exclusivity violations in emergent AND operator (qualitative analysis)
# - Recursive ACRe for nested formulas (e.g. "green OR (blue AND triangle)")
