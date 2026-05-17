"""
Mao et al. (2019) — "The Neuro-Symbolic Concept Learner: Interpreting Scenes,
Words, and Sentences from Natural Supervision"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, NamedTuple, Sequence

import numpy as np

# ── Types and DSL primitives (Appendix A) ─────────────────────────────────────

class ConceptType(Enum):
    """NS-CL distinguishes three concept vocabularies (Appendix A, Table 7)."""
    __test__ = False  # not a pytest suite
    OBJ_CONCEPT  = "obj_concept"   # Red, Cube, Metal …  (ObjConcept in DSL)
    ATTRIBUTE    = "attribute"     # Color, Shape, Size … (Attribute in DSL)
    REL_CONCEPT  = "rel_concept"   # Left, Front, …      (RelConcept in DSL)


@dataclass
class ObjConcept:
    """
    A visual concept belonging to a single attribute (§3.1, concept quantization).

    Each concept is stored as a vector in the attribute-specific embedding space.
    `attribute_weights` is a L1-normalized vector b_oc of length |A| indicating
    which attribute this concept belongs to (e.g., Red → Color).
    """
    name: str                           # e.g. "Red", "Cube"
    embedding: np.ndarray               # v_oc in the attribute embedding space
    attribute_weights: np.ndarray       # b_oc: L1-normalized, length = |attributes|


@dataclass
class AttributeOperator:
    """
    Neural operator u_a (§3.1, concept quantization).

    Each visual attribute (Color, Shape, …) is implemented as a learnable linear
    projection that maps an object's raw visual representation into an
    attribute-specific embedding space.  Cosine similarity in that space is then
    used to classify object concepts.
    """
    name: str                           # e.g. "Color", "Shape"
    weight_matrix: np.ndarray           # projection W_a: d_obj → d_embed


def attribute_project(op: AttributeOperator, obj_feat: np.ndarray) -> np.ndarray:
    """Map raw object feature into attribute embedding space via u_a (§3.1)."""
    projected: np.ndarray = op.weight_matrix @ obj_feat
    norm = float(np.linalg.norm(projected))
    if norm == 0.0:
        return projected
    return projected / norm             # unit vector for cosine similarity


# ── Concept quantization — sigmoid + cosine similarity (§3.1, Appendix C) ─────

# γ and τ are fixed scalar constants used throughout concept classification.
GAMMA_C: float = 0.5    # shifting constant γ_c
TAU_C:   float = 0.25   # scaling constant τ_c

def sigmoid(x: float) -> float:
    """σ(x) = 1 / (1 + e^{-x}), used throughout quasi-symbolic execution."""
    return 1.0 / (1.0 + math.exp(-x))

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """
    ⟨·,·⟩ cosine similarity used in concept classification (§3.1).

    The paper measures cosine *distance* (i.e. dot product of unit vectors);
    both vectors are assumed L2-normalised before calling this function.
    """
    return float(np.dot(a, b))

def obj_classify_prob(
    obj_feat: np.ndarray,
    concept: ObjConcept,
    attr_op: AttributeOperator,
    gamma: float = GAMMA_C,
    tau: float = TAU_C,
) -> float:
    """
    Probability that object o_i expresses concept oc (Appendix C, eq. for ObjClassify).

      P(oc | o_i) = σ( (⟨u_a(o_i), v_oc⟩ - γ) / τ )

    Returns a value in [0, 1].
    """
    projected = attribute_project(attr_op, obj_feat)
    sim = cosine_sim(projected, concept.embedding)
    return sigmoid((sim - gamma) / tau)

def obj_classify_vector(
    obj_feats: np.ndarray,          # shape (n, d_obj)
    concept: ObjConcept,
    attr_op: AttributeOperator,
) -> np.ndarray:                    # shape (n,)  — ObjClassify(oc) in paper
    """
    Classify all n objects against one concept in a vectorised pass.

    ObjClassify(oc)_i ∈ [0,1] is the probability that object i is concept oc.
    Used by Filter, Query, and AEQuery executors (Appendix C, Table 9).
    """
    n = obj_feats.shape[0]
    probs = np.zeros(n)
    for i in range(n):
        probs[i] = obj_classify_prob(obj_feats[i], concept, attr_op)
    return probs


def rel_classify_matrix(
    obj_feats: np.ndarray,          # shape (n, d_obj)
    rel_concept_embed: np.ndarray,  # v_rc
    rel_attr_op: AttributeOperator,
) -> np.ndarray:                    # shape (n, n) — RelClassify(rc) in paper
    """
    Pairwise relation classification (Appendix C).

    RelClassify(rc)_{j,i} is the probability that object i has relation rc w.r.t. j.
    The pair feature is formed by concatenating both object representations before
    projecting into the relation embedding space.  Here we use the same operator
    for illustration; the real model uses a separate pair-feature extractor.
    """
    n = obj_feats.shape[0]
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            pair_feat = np.concatenate([obj_feats[j], obj_feats[i]])
            # pair operator weight would normally be (d_embed, 2*d_obj); we
            # truncate for illustration by averaging the two halves.
            half = pair_feat.shape[0] // 2
            avg_feat = (pair_feat[:half] + pair_feat[half:]) / 2.0
            sim = cosine_sim(
                attribute_project(rel_attr_op, avg_feat),
                rel_concept_embed,
            )
            matrix[j, i] = sigmoid((sim - GAMMA_C) / TAU_C)
    return matrix


def ae_classify_matrix(
    obj_feats: np.ndarray,          # shape (n, d_obj)
    attr_op: AttributeOperator,
) -> np.ndarray:                    # shape (n, n) — AEClassify(a) in paper
    """
    Attribute-equality classification (Appendix C).

    AEClassify(a)_{j,i} = probability that object i and j share the same
    attribute value for attribute a.  High cosine similarity in the attribute
    space → high probability of sharing the attribute.
    """
    n = obj_feats.shape[0]
    projected = np.stack([
        attribute_project(attr_op, obj_feats[k]) for k in range(n)
    ])                              # shape (n, d_embed)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            sim = cosine_sim(projected[i], projected[j])
            matrix[j, i] = sigmoid((sim - GAMMA_C) / TAU_C)
    return matrix


# ── Object / ObjectSet probabilistic representations (Appendix C) ─────────────

# NS-CL represents intermediate execution results as soft attention vectors so
# the whole pipeline remains differentiable w.r.t. visual representations.

ObjectSetVec = np.ndarray   # shape (n,); each element ∈ [0,1] — "attention mask"
ObjectVec    = np.ndarray   # shape (n,); elements ∈ [0,1], sums to ~1

def unique_cast(obj_set: ObjectSetVec) -> ObjectVec:
    """
    Cast ObjectSet → Object via the Unique operation (Appendix C).

      Object = softmax(σ^{-1}(ObjectSet))

    where σ^{-1}(x) = logit(x) = log(x / (1-x)).
    Required when a DSL operation expects a single referent (e.g., Query).
    """
    eps = 1e-6
    clipped = np.clip(obj_set, eps, 1.0 - eps)
    logits: np.ndarray = np.log(clipped / (1.0 - clipped))  # logit function
    exp_logits: np.ndarray = np.exp(logits - float(np.max(logits)))
    result: np.ndarray = exp_logits / float(np.sum(exp_logits))
    return result


# ── DSL executor — all operations (Appendix C, Table 9) ───────────────────────

def exec_scene(n_objects: int) -> ObjectSetVec:
    """Scene() → ObjectSet: all objects selected with probability 1."""
    return np.ones(n_objects)   # out_i := 1  ∀i

def exec_filter(
    in_set: ObjectSetVec,
    oc_probs: np.ndarray,       # ObjClassify(oc), shape (n,)
) -> ObjectSetVec:
    """
    Filter(ObjectSet, ObjConcept) → ObjectSet (Table 9).

      out_i = min(in_i, ObjClassify(oc)_i)

    Fuzzy intersection: an object stays in the set only if it was already
    selected AND it matches the concept.
    """
    return np.minimum(in_set, oc_probs)  # type: ignore[no-any-return]

def exec_relate(
    in_obj: ObjectVec,
    rel_matrix: np.ndarray,     # RelClassify(rc), shape (n,n)
) -> ObjectSetVec:
    """
    Relate(Object, RelConcept) → ObjectSet (Table 9).

      out_i = Σ_j (in_j · RelClassify(rc)_{j,i})

    Weighted sum propagates the soft referent probability across the relation
    matrix to yield a new object set.
    """
    result: np.ndarray = rel_matrix.T @ in_obj   # shape (n,)
    return result

def exec_ae_relate(
    in_obj: ObjectVec,
    ae_matrix: np.ndarray,      # AEClassify(a), shape (n,n)
) -> ObjectSetVec:
    """
    AERelate(Object, Attribute) → ObjectSet (Table 9).

    Finds all objects sharing the same attribute value as the referent.
    Same weighted-sum form as Relate but using the attribute-equality matrix.
    """
    result: np.ndarray = ae_matrix.T @ in_obj
    return result

def exec_intersection(a: ObjectSetVec, b: ObjectSetVec) -> ObjectSetVec:
    """Intersection(ObjectSet, ObjectSet) → ObjectSet: element-wise min."""
    return np.minimum(a, b)     # type: ignore[no-any-return]

def exec_union(a: ObjectSetVec, b: ObjectSetVec) -> ObjectSetVec:
    """Union(ObjectSet, ObjectSet) → ObjectSet: element-wise max."""
    return np.maximum(a, b)     # type: ignore[no-any-return]

def exec_query(
    in_obj: ObjectVec,
    concepts: Sequence[ObjConcept],     # all concepts for a given attribute
    attr_op: AttributeOperator,
    obj_feats: np.ndarray,
) -> dict[str, float]:
    """
    Query(Object, Attribute) → ObjConcept (Table 9).

    Returns a probability distribution over concepts in the attribute group.
    The soft object vector weights each object's concept classification scores
    and normalises within the attribute group.
    """
    n = obj_feats.shape[0]
    unnorm: dict[str, float] = {}
    for oc in concepts:
        oc_probs = obj_classify_vector(obj_feats, oc, attr_op)
        unnorm[oc.name] = float(np.dot(in_obj, oc_probs))
    total = sum(unnorm.values()) + 1e-9
    return {k: v / total for k, v in unnorm.items()}

def exec_ae_query(
    in_obj1: ObjectVec,
    in_obj2: ObjectVec,
    ae_matrix: np.ndarray,      # AEClassify(a), shape (n,n)
) -> float:
    """
    AEQuery(Object, Object, Attribute) → Bool (Table 9).

    Soft Boolean: probability that two referents share the same attribute value.
      b = Σ_i Σ_j (in1_i · in2_j · AEClassify(a)_{j,i})
    """
    result: float = float(np.einsum("i,j,ji->", in_obj1, in_obj2, ae_matrix))
    return result

def exec_exist(in_set: ObjectSetVec) -> float:
    """
    Exist(ObjectSet) → Bool (Table 9).

    Soft Boolean: max element of the attention mask.
    """
    return float(np.max(in_set))

def exec_count(in_set: ObjectSetVec) -> float:
    """
    Count(ObjectSet) → Integer (Table 9).

    Soft count: sum of all membership probabilities.
    """
    return float(np.sum(in_set))

def exec_cless_than(a: ObjectSetVec, b: ObjectSetVec) -> float:
    """
    CLessThan(ObjectSet, ObjectSet) → Bool (Table 9).

    Differentiable less-than over soft counts.
      b = σ( (count(b) - count(a) - 1 + γ_c) / τ_c )
    """
    diff = float(np.sum(b)) - float(np.sum(a))
    return sigmoid((diff - 1.0 + GAMMA_C) / TAU_C)

def exec_cgreater_than(a: ObjectSetVec, b: ObjectSetVec) -> float:
    """CGreaterThan(ObjectSet, ObjectSet) → Bool (Table 9)."""
    diff = float(np.sum(a)) - float(np.sum(b))
    return sigmoid((diff - 1.0 + GAMMA_C) / TAU_C)

def exec_cequal(a: ObjectSetVec, b: ObjectSetVec) -> float:
    """
    CEqual(ObjectSet, ObjectSet) → Bool (Table 9).

      b = σ( (-|count(a) - count(b)| + γ_c) / (γ_c · τ_c) )
    """
    diff = abs(float(np.sum(a)) - float(np.sum(b)))
    return sigmoid((-diff + GAMMA_C) / (GAMMA_C * TAU_C))


# ── Semantic parser data structures (Appendix B) ──────────────────────────────

class OpName(str, Enum):
    """All operation tokens that OpDecoder can predict (Appendix A, Table 6)."""
    __test__ = False
    SCENE         = "Scene"
    FILTER        = "Filter"
    RELATE        = "Relate"
    AE_RELATE     = "AERelate"
    INTERSECTION  = "Intersection"
    UNION         = "Union"
    QUERY         = "Query"
    AE_QUERY      = "AEQuery"
    EXIST         = "Exist"
    COUNT         = "Count"
    CLESS_THAN    = "CLessThan"
    CGREATER_THAN = "CGreaterThan"
    CEQUAL        = "CEqual"


# How many non-concept sub-tree inputs each operation needs (Appendix B).
OP_INPUT_ARITIES: dict[str, int] = {
    "Scene": 0, "Filter": 1, "Relate": 1, "AERelate": 1,
    "Intersection": 2, "Union": 2, "Query": 1, "AEQuery": 2,
    "Exist": 1, "Count": 1, "CLessThan": 2, "CGreaterThan": 2, "CEqual": 2,
}

# Whether the operation requires a concept parameter (Appendix B).
OP_NEEDS_CONCEPT: dict[str, bool] = {
    "Scene": False, "Filter": True, "Relate": True, "AERelate": True,
    "Intersection": False, "Union": False, "Query": True, "AEQuery": True,
    "Exist": False, "Count": False, "CLessThan": False,
    "CGreaterThan": False, "CEqual": False,
}


@dataclass
class ProgramNode:
    """
    One node in the hierarchical program tree (Appendix B, Algorithm 1).

    Programs are generated sequence-to-tree (Dong & Lapata, 2016):
    the GRU decoder produces op tokens top-down; concept parameters are
    selected from the concept set {c_i} extracted from the question.
    """
    op: str                                     # operation name from DSL
    concept: str | None = None                  # concept parameter if required
    inputs: list[ProgramNode] = field(default_factory=list)   # child sub-trees


def program_depth(node: ProgramNode) -> int:
    """
    Depth of a program tree.

    Used in curriculum learning to stage question complexity (Appendix E):
    depth-3 programs for Stage 1 (object concepts), depth-<5 for Stage 2
    (relational), full depth for Stage 3.
    """
    if not node.inputs:
        return 1
    return 1 + max(program_depth(child) for child in node.inputs)


def program_to_str(node: ProgramNode) -> str:
    """Human-readable program string, e.g. Query(Shape, Filter(Cube, Scene()))."""
    args: list[str] = []
    if node.concept is not None:
        args.append(node.concept)
    args.extend(program_to_str(child) for child in node.inputs)
    return f"{node.op}({', '.join(args)})"


# ── Curriculum learning stages (§3.2, Appendix E) ─────────────────────────────

@dataclass
class CurriculumStage:
    """
    One stage of NS-CL's four-phase curriculum (Figure 4A).

    Curriculum is essential: removing it prevents convergence of either the
    visual perception module or the joint perception+parser training (Appendix E).
    """
    stage_id: int
    max_program_depth: int | None   # None = unrestricted (stage 3)
    max_objects_in_scene: int       # gradually increases from 3 → 10
    frozen_modules: list[str]       # which parameter groups are frozen


CURRICULUM: list[CurriculumStage] = [
    CurriculumStage(
        stage_id=1,
        max_program_depth=3,        # depth-3 only: Query/Exist/Count/AEQuery
        max_objects_in_scene=3,
        frozen_modules=[],          # perception trains freely
    ),
    CurriculumStage(
        stage_id=2,
        max_program_depth=5,        # adds Relate, AERelate programs
        max_objects_in_scene=6,
        frozen_modules=["obj_concept_embeddings", "attr_operators"],
    ),
    CurriculumStage(
        stage_id=3,
        max_program_depth=None,     # full CLEVR question set
        max_objects_in_scene=10,
        frozen_modules=["perception"],  # parser trains; perception frozen initially
    ),
]

def select_curriculum_questions(
    programs: list[ProgramNode],
    stage: CurriculumStage,
) -> list[ProgramNode]:
    """Filter a question pool to those appropriate for a curriculum stage."""
    if stage.max_program_depth is None:
        return programs
    return [p for p in programs if program_depth(p) <= stage.max_program_depth]


# ── REINFORCE + off-policy spurious-program suppression (§3.2, Appendix D) ────

class RewardSignal(NamedTuple):
    """Outcome of executing a candidate program on one (image, question, answer) triple."""
    program_str: str
    is_correct: bool    # r ∈ {0, 1} — binary reward for REINFORCE

def reinforce_gradient_weight(
    program_log_prob: float,
    reward: float,
) -> float:
    """
    REINFORCE policy-gradient weight for the semantic parser (§3.2).

      ∇Θ_s ≈ r · ∇ log Pr[P = SemanticParse(Q; Θ_s)]

    Returns the scalar multiplier r (the reward) to be applied to the
    log-probability gradient.  Williams (1992).
    """
    return reward   # gradient = reward × ∇ log P; return scaling factor only

def spurious_suppression_weight(
    program_log_prob: float,
    reward: float,
) -> float:
    """
    Down-weight spurious programs using importance sampling (Appendix D).

    A program is spurious if it reaches the correct answer by coincidence.
    The loss is reweighted by Pr[p] so that spurious programs receive
    diminishing gradient as training progresses:

      loss ∝ Pr[p] · (-log Pr[p])   (only for correct programs)

    Here we return the importance weight Pr[p] = exp(log_prob).
    """
    if reward == 0.0:
        return 0.0
    return math.exp(program_log_prob)   # Pr[p]; multiplied with -log Pr[p] externally


# ── Optimization objective (§3.2) ─────────────────────────────────────────────

def concept_learning_loss(predicted_prob: float, target: float) -> float:
    """
    KL-divergence component of the optimization objective (§3.2).

    ∇Θ_v is computed as ∇Θ_v E_P[D_KL(Executor(Perception(S; Θ_v), P) ‖ A)].
    For a single binary answer prediction this reduces to binary cross-entropy.
    """
    eps = 1e-9
    p = max(min(predicted_prob, 1.0 - eps), eps)
    t = max(min(target, 1.0 - eps), eps)
    return -(t * math.log(p) + (1.0 - t) * math.log(1.0 - p))


# ── Cross-domain transfer and generalization (§4.3, §4.5) ─────────────────────

@dataclass
class DomainAdaptationConfig:
    """
    Configuration for transferring NS-CL to a new program domain (§4.5).

    The key insight: visual concept embeddings and attribute operators are
    domain-agnostic.  Only a new semantic parser (DSL + GRU decoder) needs
    training on the new domain.  No fine-tuning of visual perception is needed.
    """
    freeze_attr_operators: bool = True      # keep attribute projections frozen
    freeze_concept_embeddings: bool = True  # keep concept vectors frozen
    new_dsl_operations: list[str] = field(default_factory=list)
    # e.g. ["FilterMost", "BelongTo"] for the Minecraft extension (Appendix G.1)


@dataclass
class CoGenTConfig:
    """
    CLEVR-CoGenT generalisation to new visual compositions (§4.3).

    NS-CL's solution: train concept embeddings jointly with the semantic parser
    on Split A, but keep attribute operators (u_a) frozen.  Because distinct
    embedding spaces exist per attribute, color and shape concepts cannot
    co-adapt, preventing colour-based shape shortcuts.
    """
    freeze_attr_operators: bool = True      # critical for CoGenT generalisation
    split_a_accuracy: float = 0.988
    split_b_accuracy: float = 0.989         # near-perfect cross-split transfer


# ── CLEVR benchmark context ────────────────────────────────────────────────────

@dataclass
class CLEVRBenchmarkResult:
    """Summary of NS-CL results on CLEVR VQA (Table 4)."""
    model: str
    program_annotations_required: int      # 0 for NS-CL vs 700 K for TbD/IEP
    overall_accuracy: float
    count_accuracy: float
    data_efficiency_10pct: float           # accuracy using only 10% of training data


NS_CL_RESULT = CLEVRBenchmarkResult(
    model="NS-CL",
    program_annotations_required=0,
    overall_accuracy=0.992,
    count_accuracy=0.982,
    data_efficiency_10pct=0.989,    # Table 3: 98.9% at 10% data vs 54-68% for baselines
)


# ── Examples ──────────────────────────────────────────────────────────────────

def test_exec_scene_returns_all_ones() -> None:
    result = exec_scene(4)
    assert result.shape == (4,)
    assert bool(np.all(result == 1.0))

def test_exec_filter_is_soft_intersection() -> None:
    in_set  = np.array([1.0, 1.0, 0.5, 0.0])
    oc_prob = np.array([0.9, 0.1, 0.8, 0.9])
    out = exec_filter(in_set, oc_prob)
    expected = np.array([0.9, 0.1, 0.5, 0.0])
    assert bool(np.allclose(out, expected))

def test_unique_cast_sums_to_one() -> None:
    obj_set = np.array([0.9, 0.3, 0.1, 0.05])
    obj_vec = unique_cast(obj_set)
    assert bool(np.isclose(float(np.sum(obj_vec)), 1.0, atol=1e-6))
    # highest-probability element should remain the most attended
    assert int(np.argmax(obj_vec)) == 0

def test_exec_exist_reflects_max_membership() -> None:
    empty  = np.array([0.05, 0.02, 0.01])
    filled = np.array([0.95, 0.1,  0.3 ])
    assert exec_exist(empty) < 0.1
    assert exec_exist(filled) > 0.9

def test_exec_count_soft_sum() -> None:
    in_set = np.array([0.9, 0.8, 0.1, 0.05])
    c = exec_count(in_set)
    assert abs(c - 1.85) < 1e-6

def test_exec_cless_than_ordering() -> None:
    few  = np.array([0.9, 0.0, 0.0])
    many = np.array([0.9, 0.9, 0.9])
    assert exec_cless_than(few, many) > 0.5
    assert exec_cless_than(many, few) < 0.5

def test_exec_cequal_same_count() -> None:
    a = np.array([0.9, 0.1, 0.0])
    b = np.array([0.0, 0.9, 0.1])
    # both approximately 1 object selected
    eq = exec_cequal(a, b)
    assert eq > 0.5

def test_program_depth_leaf_is_one() -> None:
    scene = ProgramNode(op="Scene")
    assert program_depth(scene) == 1

def test_program_depth_filter_scene_is_two() -> None:
    prog = ProgramNode(op="Filter", concept="Red", inputs=[ProgramNode(op="Scene")])
    assert program_depth(prog) == 2

def test_program_to_str_roundtrip() -> None:
    prog = ProgramNode(
        op="Query",
        concept="Shape",
        inputs=[ProgramNode(op="Filter", concept="Red", inputs=[ProgramNode(op="Scene")])],
    )
    s = program_to_str(prog)
    assert "Query" in s
    assert "Filter" in s
    assert "Scene" in s

def test_curriculum_stage1_depth_filter() -> None:
    shallow = ProgramNode(op="Query", concept="Color",
                          inputs=[ProgramNode(op="Filter", concept="Cube",
                                             inputs=[ProgramNode(op="Scene")])])
    deep = ProgramNode(op="Query", concept="Color",
                       inputs=[ProgramNode(op="Filter", concept="Red",
                                          inputs=[ProgramNode(op="Relate", concept="Left",
                                                              inputs=[ProgramNode(op="Scene")])])])
    stage1 = CURRICULUM[0]
    selected = select_curriculum_questions([shallow, deep], stage1)
    assert shallow in selected
    assert deep not in selected   # depth 4 > max depth 3

def test_spurious_suppression_zero_reward() -> None:
    assert spurious_suppression_weight(-0.5, 0.0) == 0.0

def test_sigmoid_boundaries() -> None:
    assert abs(sigmoid(0.0) - 0.5) < 1e-9
    assert sigmoid(100.0) > 0.99
    assert sigmoid(-100.0) < 0.01

def test_concept_learning_loss_perfect_prediction() -> None:
    loss = concept_learning_loss(1.0 - 1e-9, 1.0)
    assert loss < 1e-6

def test_exec_intersection_commutativity() -> None:
    a = np.array([0.8, 0.3, 0.6])
    b = np.array([0.5, 0.9, 0.4])
    assert bool(np.allclose(exec_intersection(a, b), exec_intersection(b, a)))

def test_exec_union_commutativity() -> None:
    a = np.array([0.8, 0.3, 0.6])
    b = np.array([0.5, 0.9, 0.4])
    assert bool(np.allclose(exec_union(a, b), exec_union(b, a)))

def test_obj_classify_prob_range() -> None:
    rng = np.random.default_rng(0)
    d = 16
    feat = rng.standard_normal(d)
    embed = rng.standard_normal(d)
    embed /= float(np.linalg.norm(embed))
    W = rng.standard_normal((d, d))
    op = AttributeOperator(name="Color", weight_matrix=W)
    attr_weights = np.ones(3) / 3.0
    concept = ObjConcept(name="Red", embedding=embed, attribute_weights=attr_weights)
    p = obj_classify_prob(feat, concept, op)
    assert 0.0 <= p <= 1.0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Mask R-CNN object proposal generation (§3.1) — requires a full CNN; stdlib+numpy only
# uncovered: ResNet-34 region/image feature extraction (§3.1) — requires deep learning framework
# uncovered: GRU encoder IEncoder (Appendix B) — recurrent network, not expressible in numpy
# uncovered: GRU operation decoder OpDecoder (Appendix B) — requires learned GRU parameters
# uncovered: concept decoder ConceptDecoder attention (Appendix B) — neural attention mechanism
# uncovered: output encoders OEncoder_i (Appendix B) — GRU cell, requires framework
# uncovered: positional word embeddings (Appendix B) — requires embedding lookup table
# uncovered: GloVe concept embeddings for VQS (Appendix G.2) — external pretrained embeddings
# uncovered: ImageNet pretraining of ResNet-34 (§3.1, Appendix F.2) — pretrained checkpoint
# uncovered: bidirectional GRU question encoding (Appendix B) — recurrent architecture
# uncovered: FilterMost / BelongTo Minecraft DSL extensions (Appendix G.1) — domain-specific ops
# uncovered: image-caption retrieval DSL (§4.5) — new DSL defined in Johnson et al. 2015
