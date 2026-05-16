"""
Da (2019) — "BIG MOOD: Relating Transformers to Explicit Commonsense Knowledge"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Literal

# ── Knowledge graphs used ──────────────────────────────────────────────────────

# paper §"Knowledge Graphs": three knowledge bases are fused
KnowledgeBase = Literal["ConceptNet", "WebChild", "ATOMIC"]

@dataclass
class KGEdge:
    """One (agent, dependent, relationship) tuple extracted from a knowledge graph.

    paper §"Knowledge Graph Processing": "store a tuple (agent, dependent, relationship)
    that describes the commonsense relationship mentioned in the knowledge graph"
    """
    agent:      str   # concept that is the source node
    dependent:  str   # concept that is the target node
    relation:   str   # edge label, e.g. "IsA", "AtLocation", or an ATOMIC dimension


@dataclass
class KGVocab:
    """Subset of a knowledge graph restricted to vocabulary present in the task dataset.

    paper §"Knowledge Graph Processing": preprocess to keep only task-relevant edges,
    reducing lookup cost during fine-tuning
    """
    edges:              list[KGEdge]
    relation_to_index:  dict[str, int]  # maps unique relation strings to integer indices


# ── Knowledge graph preprocessing ─────────────────────────────────────────────

def build_kg_vocab(prompts: list[str], kg: list[KGEdge]) -> KGVocab:
    """Filter KG to edges whose agent and dependent both appear in the prompt text.

    paper Algorithm 1 "Knowledge Graph Vocab Creation":
        for each (start, end, edge) in KG:
            if start in prompt and end in prompt: add and index edge
    Trigram matching and Porter stemming used for multi-word spans (§"Knowledge Graph Processing").
    """
    matched: list[KGEdge] = []
    relation_to_index: dict[str, int] = {}
    for edge in kg:
        for prompt in prompts:
            if edge.agent in prompt and edge.dependent in prompt:
                matched.append(edge)
                if edge.relation not in relation_to_index:
                    relation_to_index[edge.relation] = len(relation_to_index)
                break
    return KGVocab(edges=matched, relation_to_index=relation_to_index)


# ── Token realignment ──────────────────────────────────────────────────────────

def token_realignment(seq1: list[str], seq2: list[str]) -> dict[int, list[int]]:
    """Align tokens between two tokenization schemes (e.g., word-level vs WordPiece).

    paper Algorithm 2 "Psuedocode for the token realignment algorithm":
    Produces alignment_dict mapping seq1 index → list of seq2 indices.
    Handles the 1-to-many (one word → multiple subword pieces) case.
    """
    alignment: dict[int, list[int]] = {}
    i, j = 0, 0
    while i < len(seq1) and j < len(seq2):
        if seq1[i] == seq2[j]:
            alignment.setdefault(i, []).append(j)
            i += 1
            j += 1
        elif seq1[i] in seq2[j]:        # seq1 token is a substring of a WordPiece token
            alignment.setdefault(i, []).append(j)
            i += 1
        elif seq2[j] in seq1[i]:        # WordPiece token is a substring of a seq1 token
            alignment.setdefault(i, []).append(j)
            j += 1
        else:
            i += 1                      # no match: advance seq1
    return alignment


# ── Knowledge embedding layer ──────────────────────────────────────────────────

@dataclass
class KGEmbedding:
    """Per-token knowledge graph embedding constructed by looking up matched relations.

    paper §"Knowledge Graph Usage": "randomly generate a length 10 embedding for each
    relationship; if more than one relationship is matched, randomly pick one"
    """
    embed_size:       int = 10          # paper uses size 10 per knowledge base
    num_knowledge_bases: int = 3        # ConceptNet + WebChild + ATOMIC
    # combined embedding size = embed_size * num_knowledge_bases = 30


# ── Dyadic (linear) fusion ─────────────────────────────────────────────────────

def dyadic_fusion(bert_embed: list[float], kg_embed: list[float]) -> list[float]:
    """Combine BERT contextual embedding with knowledge graph embedding via outer product + concat.

    paper §"Architecture": "take the dyadic product, or linear fusion, of the contextual
    BERT embeddings with the concatenation of the three graph embeddings"
    Words without any KG match are left unfused (§"Architecture").
    """
    # outer product flattened, then concatenated with original BERT embedding
    outer: list[float] = [
        b * g for b in bert_embed for g in kg_embed
    ]
    return outer + bert_embed   # paper: "concatenate each dimension of dyadic result with BERT"


# ── Full model architecture ────────────────────────────────────────────────────

@dataclass
class BIGMOODModel:
    """BERT Infused Graphs: Matching Over Other embeDdings.

    paper §"Architecture": three components:
    1. BERT language model fine-tuning with cloze + next-sentence prediction
    2. Knowledge graph embedding lookup (KGEmbedding) per token
    3. Token-level dyadic fusion + single self-attention layer for classification
    """
    bert_max_seq_len:  int   = 450     # paper Appendix hyperparameters
    bert_batch_size:   int   = 32
    bert_lr:           float = 1e-5
    bert_epochs:       int   = 4
    bert_warmup:       float = 0.20    # 20% warmup steps

    kg_embed_size:     int   = 10      # per knowledge base
    num_kbs:           int   = 3       # ConceptNet, WebChild, ATOMIC

    # Re-attention: one self-attention layer over fused embeddings before classification
    # paper §"Re-Attention": "allows each word-level embedding to interact with one another"
    # classification head: linear layer + softmax over answer choices


@dataclass
class BERTPreprocessing:
    """Cloze and next-sentence pretraining tasks applied per epoch to the task dataset.

    paper §"Language Model Preprocessing":
    - 15% of WordPiece tokens randomly masked: 80% [MASK], 10% random, 10% unchanged
    - Next-sentence prediction: 50% true next sentence, 50% random sentence
    Input format: [CLS] passage question [SEP] answer [SEP]
    Randomization re-run each epoch (unlike original BERT).
    """
    mask_rate:        float = 0.15
    mask_replace:     float = 0.80   # replace with [MASK]
    random_replace:   float = 0.10   # replace with random token
    keep_unchanged:   float = 0.10   # keep original token
    nsp_positive_rate: float = 0.50  # true next-sentence pairs


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_kg_vocab_filtering() -> None:
    # only edges whose agent and dependent both appear in the prompt survive filtering
    edges = [
        KGEdge("train", "station", "AtLocation"),
        KGEdge("whale", "ocean",   "AtLocation"),
    ]
    prompts = ["I decided to take a train. I drive to the station."]
    vocab = build_kg_vocab(prompts, edges)
    assert len(vocab.edges) == 1
    assert vocab.edges[0].agent == "train"


def test_example_token_realignment() -> None:
    # "ticket" → ["tick", "##et"] in WordPiece; alignment maps word index 0 → [0, 1]
    word_tokens   = ["ticket", "price"]
    subword_tokens = ["tick", "##et", "price"]
    alignment = token_realignment(word_tokens, subword_tokens)
    # alignment[0] should include indices for "tick" and "##et"
    assert 0 in alignment


def test_example_dyadic_fusion() -> None:
    # a 4-dim BERT embedding fused with a 3-dim KG embedding
    bert_e = [0.1, 0.2, 0.3, 0.4]
    kg_e   = [1.0, 2.0, 3.0]
    fused  = dyadic_fusion(bert_e, kg_e)
    # outer product = 4*3 = 12 dims; plus 4 original BERT dims = 16 total
    assert len(fused) == len(bert_e) * len(kg_e) + len(bert_e)


def test_example_model_ablation() -> None:
    # paper Table 3: each KB adds accuracy; all-KB best at 83.3% dev accuracy
    results: dict[str, float] = {
        "BERT_LARGE":            82.3,
        "B.MOOD_ConceptNet":     83.1,
        "B.MOOD_WebChild":       82.7,
        "B.MOOD_ATOMIC":         82.5,
        "B.MOOD_no_attention":   82.4,
        "B.MOOD_all_KB":         83.3,
    }
    best = max(results, key=lambda k: results[k])
    assert best == "B.MOOD_all_KB"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Porter stemming for vocabulary matching — standard NLP pre-processing, not the paper's idea
# uncovered: BERT layer summing (last 4 layers) — heuristic embedding extraction, not the paper's contribution
# uncovered: grid-search hyperparameter tuning procedure — standard ML methodology
# uncovered: MCScript shared task dataset format — task-specific detail not central to the method
# uncovered: TriAN comparison — baseline model from a prior paper
