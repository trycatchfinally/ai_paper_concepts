"""
Su et al. (2022) — "MICO: A Multi-alternative Contrastive Learning Framework for Commonsense Knowledge Representation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Literal

# ── Commonsense knowledge graph ────────────────────────────────────────────────

@dataclass
class CKGTriple:
    """One (h, r, t) knowledge triple from a commonsense knowledge graph.

    paper §"Knowledge Triplets to Sequence Pairs" (§3.1):
    "Knowledge triplet e ∈ E is composed by (h, r, t) where head entity h and tail
    entity t are entities from V and r is from R"
    Nodes are non-canonicalized free-form text (e.g. "PersonX ask if PersonY had seen").
    """
    head:     str   # h — head entity as free-form text
    relation: str   # r — e.g. "xWant", "AtLocation"
    tail:     str   # t — tail entity as free-form text


# ── Sequence pair construction ─────────────────────────────────────────────────

@dataclass
class RelationTemplate:
    """Natural language template substituting a symbolic relation token.

    paper §3.1: "we design natural language templates to replace the original relations
    and connect them to entities, forming context-aware sequences"
    Example: xWant → "as a result, PersonX wants"
    Also includes reverse template r^{-1} to connect the tail entity as a premise.
    """
    relation:          str   # symbolic relation, e.g. "xWant"
    forward_template:  str   # e.g. "as a result, PersonX wants"
    reverse_template:  str   # r^{-1}: template connecting tail as premise


@dataclass
class SequencePair:
    """One (P, A) input pair created from a knowledge triple.

    paper §3.1: "converts the knowledge triplets (h,r,t) into sequence pairs (P,A)
    (P for premise and A for alternative)"
    One head node h may connect to multiple tail nodes → {A_1, A_2, A_3, ...}
    """
    premise:     str          # P — constructed from head + relation template
    alternative: str          # A — constructed from tail + relation template
    source_triple: CKGTriple  # the triple this pair was derived from


def triple_to_sequence_pair(
    triple:   CKGTriple,
    template: RelationTemplate,
) -> SequencePair:
    """Convert a knowledge triple to a (premise, alternative) sequence pair.

    paper §3.1 and Figure 3: relation replaced by natural language template;
    reverse relation r^{-1} produces an additional sequence pair from the tail perspective.
    """
    premise     = f"{triple.head} {template.forward_template}"
    alternative = f"{triple.head} {template.forward_template} {triple.tail}"
    return SequencePair(premise=premise, alternative=alternative, source_triple=triple)


# ── MICO encoder ──────────────────────────────────────────────────────────────

@dataclass
class MICOEncoder:
    """Transformer encoder (BERT) that maps sequence pairs to embedding vectors.

    paper §"MICO" (§3.2):
    Input: [CLS] x_0 x_1 ... x_n [SEP]
    Representation: hidden state of [CLS] token from the last layer
        s = E_p[0]   (premise representation)
        g = E_a[0]   (alternative representation)
    """
    model_name: str = "bert-base"  # paper uses BERT or RoBERTa as backbone

    def encode(self, text: str) -> list[float]:
        """Stub: returns [CLS] hidden state from the last transformer layer."""
        return []   # placeholder


def cosine_similarity(s: list[float], g: list[float]) -> float:
    """Similarity function used to measure distance between sequence pair embeddings.

    paper §"MICO" (eq. 3): sim(s, g) = f(s, g) where f is cosine similarity or dot product
    """
    dot = sum(si * gi for si, gi in zip(s, g))
    norm_s = math.sqrt(sum(si * si for si in s))
    norm_g = math.sqrt(sum(gi * gi for gi in g))
    if norm_s == 0 or norm_g == 0:
        return 0.0
    return dot / (norm_s * norm_g)


# ── Contrastive loss ───────────────────────────────────────────────────────────

def contrastive_loss_single(
    sim_positive: float,
    sim_negatives: list[float],
    temperature:  float = 0.05,
) -> float:
    """InfoNCE-style contrastive loss for one sequence pair in a batch.

    paper §"MICO" (eq. 4):
        ℓ_i = -log [ exp(sim(s_i, g^+_i)/τ) / Σ_j exp(sim(s_i, g^+_j)/τ) ]
    Positives: alternative from the same triple.
    Negatives: alternatives from other triples in the batch.
    """
    numerator   = math.exp(sim_positive / temperature)
    denominator = numerator + sum(math.exp(s / temperature) for s in sim_negatives)
    return -math.log(numerator / denominator)


# ── Multi-alternative hard positive selection ─────────────────────────────────

def select_hard_positive(
    premise_embed:      list[float],
    alternative_embeds: list[list[float]],
) -> list[float]:
    """Select the positive alternative with the lowest similarity to the premise.

    paper §"MICO" (eq. 5): g_p = min{sim(s, g^+_1), ..., sim(s, g^+_k)}
    "selecting the alternative with the least similarity would increase the training loss"
    — forces the model to pull together the hardest positive pair (§3.2)
    """
    similarities = [cosine_similarity(premise_embed, a) for a in alternative_embeds]
    min_idx = similarities.index(min(similarities))
    return alternative_embeds[min_idx]


def multi_alternative_contrastive_loss(
    s_i:      list[float],          # premise embedding for sample i
    g_p:      list[float],          # hard positive alternative (from select_hard_positive)
    batch_alternatives: list[list[list[float]]],  # [N samples][k alternatives each]
    temperature: float = 0.05,
    i: int = 0,
) -> float:
    """Multi-alternative contrastive loss.

    paper §"MICO" (eq. 6):
        L_i = -log [ exp(sim(s_i, g_p)/τ) / (exp(sim(s_i,g_p)/τ) + δ_{ij} Σ_j Σ_o exp(sim(s_i,g^+_{j,o})/τ)) ]
    δ_{ij} = 1 if i ≠ j (exclude own alternatives from denominator negatives).
    """
    pos = math.exp(cosine_similarity(s_i, g_p) / temperature)
    neg_sum = 0.0
    for j, alts in enumerate(batch_alternatives):
        if j != i:
            for alt in alts:
                neg_sum += math.exp(cosine_similarity(s_i, alt) / temperature)
    return -math.log(pos / (pos + neg_sum + 1e-9))


# ── Downstream task unification ────────────────────────────────────────────────

TaskType = Literal[
    "zero_shot_cqa",             # commonsense question answering without task-specific training
    "inductive_ckg_completion",  # predict tail entity for unseen head entities
]

@dataclass
class UnifiedInference:
    """Shared inference procedure for both downstream tasks via semantic matching.

    paper §Introduction: "both CKGC and zero-shot CQA can be formulated in a unified way,
    where a question can be constructed based on the head entity and relation in a knowledge
    graph, and then finding the tail entity, which is regarded as an answer"
    Evaluation: distance score between premise and each candidate answer embedding.
    """
    task: TaskType
    encoder: MICOEncoder = field(default_factory=MICOEncoder)

    def predict(self, premise: str, candidates: list[str]) -> str:
        """Return the candidate with the highest similarity to the premise embedding."""
        p_embed = self.encoder.encode(premise)
        scores  = [cosine_similarity(p_embed, self.encoder.encode(c)) for c in candidates]
        return candidates[scores.index(max(scores))]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_triple_to_pair() -> None:
    # paper Figure 3: ATOMIC triple (h, xWant, t) → sequence pair (P, A)
    triple = CKGTriple(
        head     = "PersonX ask if PersonY had seen",
        relation = "xWant",
        tail     = "to know more",
    )
    template = RelationTemplate(
        relation         = "xWant",
        forward_template = "as a result, PersonX wants",
        reverse_template = "PersonX wants to",
    )
    pair = triple_to_sequence_pair(triple, template)
    assert "PersonX" in pair.premise
    assert pair.source_triple is triple


def test_example_hard_positive_selection() -> None:
    # select the alternative that is LEAST similar to the premise (hardest to pull in)
    premise = [1.0, 0.0]
    alts = [
        [0.9,  0.1],   # very similar to premise — easy positive
        [0.0,  1.0],   # dissimilar — hard positive
        [0.5,  0.5],
    ]
    hard = select_hard_positive(premise, alts)
    assert hard == [0.0, 1.0]


def test_example_contrastive_loss_decreases_with_higher_sim() -> None:
    # when the positive similarity is high and negatives are low, loss should be small
    loss_good = contrastive_loss_single(sim_positive=0.9, sim_negatives=[-0.5, -0.3])
    loss_bad  = contrastive_loss_single(sim_positive=0.1, sim_negatives=[0.8,  0.7])
    assert loss_good < loss_bad


def test_example_unified_task_formulation() -> None:
    # paper §Introduction: SIQA example — question answered by semantic matching
    # "PersonX ask if PersonY had seen" — correct: answer with highest CKG similarity
    inference = UnifiedInference(task="zero_shot_cqa")
    # real usage would compute proper embeddings; stub encoder returns [] for all
    candidates = ["leaves PersonX's book", "calls PersonX", "asks PersonX to leave"]
    # with stub encoder all similarities are 0 — just verify the call doesn't error
    result = inference.predict("PersonX ask if PersonY had seen", candidates)
    assert result in candidates


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full transformer (BERT/RoBERTa) internals — standard LM, not MICO's contribution
# uncovered: ConceptNet-specific template designs — detailed appendix content
# uncovered: graph neural network baselines (MHGRN, QA-GNN) — prior work, not MICO
# uncovered: inductive CKGC evaluation protocol — task-specific evaluation details
# uncovered: temperature hyperparameter tuning — empirical ablation
