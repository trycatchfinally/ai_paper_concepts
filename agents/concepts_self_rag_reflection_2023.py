"""
Asai et al. (2023) — "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ── Reflection tokens ─────────────────────────────────────────────────────────

class RetrieveToken(Enum):
    """paper: [Retrieve] reflection token — binary decision on whether to call retriever (§3)"""
    YES  = "Retrieve"     # model judges retrieval would help
    NO   = "No Retrieve"  # model skips retrieval for this segment


class IsRelToken(Enum):
    """paper: [IsREL] critique token — relevance of a retrieved passage to the query (§3)"""
    RELEVANT    = "Relevant"
    IRRELEVANT  = "Irrelevant"


class IsSuppToken(Enum):
    """paper: [IsSUP] critique token — whether output is supported by passage (§3)"""
    FULLY_SUPPORTED    = "Fully supported"
    PARTIALLY_SUPPORTED = "Partially supported"
    NO_SUPPORT         = "No support"


class IsUsefulToken(Enum):
    """paper: [IsUSE] critique token — overall utility of the generated segment (§3)"""
    SCORE_5 = 5   # most useful
    SCORE_4 = 4
    SCORE_3 = 3
    SCORE_2 = 2
    SCORE_1 = 1   # least useful


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class Passage:
    """A retrieved document passage; used as context in segment generation."""
    text:  str
    score: float = 0.0   # retriever relevance score


@dataclass
class Segment:
    """
    One generated output chunk, interleaved with reflection tokens.
    paper: each 'segment' is a paragraph-length unit of generation (§3)
    """
    text:      str
    passage:   Optional[Passage]    # None when retrieve=NO
    is_rel:    Optional[IsRelToken] # None when no passage attached
    is_sup:    Optional[IsSuppToken]
    is_useful: IsUsefulToken
    retrieve:  RetrieveToken        # [Retrieve] token that preceded this segment


@dataclass
class SelfRAGOutput:
    """
    Full generation output from Self-RAG for one input prompt.
    paper: sequence of (retrieve decision, passages, segment, critique tokens) (Fig. 1 right)
    """
    segments: list[Segment] = field(default_factory=list)

    def final_text(self) -> str:
        """Concatenate segment texts, dropping reflection tokens."""
        return " ".join(s.text for s in self.segments)


# ── Critic model training ──────────────────────────────────────────────────────

@dataclass
class CriticTrainingExample:
    """
    Supervised example for the critic model.
    paper: critic is supervised on (input, output, reflection token) triples
    collected via GPT-4 prompting, then applied offline to annotate the training corpus (§4)
    """
    input_prompt:    str
    generated_text:  str
    retrieve_label:  RetrieveToken
    is_rel_label:    Optional[IsRelToken]
    is_sup_label:    Optional[IsSuppToken]
    is_useful_label: IsUsefulToken


# ── Generator training ─────────────────────────────────────────────────────────

@dataclass
class AugmentedTrainingExample:
    """
    Training example for the generator LM after corpus annotation.
    paper: original text interleaved with reflection tokens and retrieved passages,
    used with standard next-token prediction loss (§4)
    """
    original_text:           str
    interleaved_with_tokens: str   # text + [Retrieve] + passage + [IsREL] + ... tokens


# ── Inference: segment-level beam search ──────────────────────────────────────

@dataclass
class BeamSearchConfig:
    """
    Inference-time hyperparameters for customizable decoding.
    paper: segment-level beam search using weighted sum of critique token probabilities (§3.3)
    """
    beam_width:           int   = 4
    retrieve_threshold:   float = 0.5    # [Retrieve]=YES probability threshold
    weight_is_sup:        float = 1.0    # weight for [IsSUP] in segment score
    weight_is_useful:     float = 1.0    # weight for [IsUSE] in segment score
    # paper: adjusting these weights lets users trade off citation precision vs. completeness


def score_segment(
    seg: Segment,
    cfg: BeamSearchConfig,
) -> float:
    """
    Segment score = weighted sum of critique token probabilities.
    paper: score(y_t, d_t) = p([IsSUP]) * w_sup + p([IsUSE]) * w_use (§3.3 eq.)
    Stubs: actual probabilities come from LM output distributions, not enum values.
    """
    sup_score    = 1.0 if seg.is_sup == IsSuppToken.FULLY_SUPPORTED else 0.5
    useful_score = (seg.is_useful.value / 5.0) if seg.is_useful else 0.0
    return cfg.weight_is_sup * sup_score + cfg.weight_is_useful * useful_score


def inference_step(
    prompt:      str,
    passages:    list[Passage],
    retrieve:    RetrieveToken,
    cfg:         BeamSearchConfig,
) -> list[Segment]:
    """
    Pseudocode for one inference step: generate candidates per passage, score, keep top-k.
    paper: for each retrieved passage d, generate segment y in parallel, then score (§3.3)
    """
    # step 1: if retrieve==NO, generate one segment without any passage
    # step 2: if retrieve==YES, generate one candidate segment per passage in parallel
    # step 3: score each (segment, passage) pair with critique tokens
    # step 4: keep beam_width highest-scoring candidates for next step
    candidates: list[Segment] = []  # populated by LM generation (stubbed)
    return sorted(candidates, key=lambda s: score_segment(s, cfg), reverse=True)[: cfg.beam_width]


# ── Comparison: plain RAG vs. Self-RAG ────────────────────────────────────────

def plain_rag_retrieve_always(
    prompt:   str,
    top_k:    int = 5,
) -> list[Passage]:
    """
    Baseline: retrieve fixed k passages regardless of whether retrieval is needed.
    paper: 'indiscriminately retrieving a fixed number of passages' (§1, Fig. 1 left)
    """
    ...  # retriever call stubbed
    return []


def self_rag_retrieve_on_demand(
    prompt:          str,
    retrieve_token:  RetrieveToken,
    top_k:           int = 5,
) -> list[Passage]:
    """
    Self-RAG: only call retriever when [Retrieve]=YES.
    paper: 'adaptively retrieves passages on-demand' (§1)
    """
    if retrieve_token == RetrieveToken.NO:
        return []
    ...  # retriever call stubbed
    return []


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_retrieve_token_decision() -> None:
    # illustrates: model emits [Retrieve]=YES/NO before each segment
    p = Passage(text="California was named after a fictional island in a Spanish novel.")
    seg_with = Segment(
        text     = "California got its name from a 16th-century novel.",
        passage  = p,
        is_rel   = IsRelToken.RELEVANT,
        is_sup   = IsSuppToken.FULLY_SUPPORTED,
        is_useful= IsUsefulToken.SCORE_5,
        retrieve = RetrieveToken.YES,
    )
    seg_without = Segment(
        text     = "My best summer vacation was a road trip.",
        passage  = None,
        is_rel   = None,
        is_sup   = None,
        is_useful= IsUsefulToken.SCORE_4,
        retrieve = RetrieveToken.NO,
    )
    assert seg_with.retrieve == RetrieveToken.YES
    assert seg_without.passage is None


def test_example_critique_token_scoring() -> None:
    # illustrates: segment score depends on [IsSUP] and [IsUSE] weights
    cfg = BeamSearchConfig(weight_is_sup=1.0, weight_is_useful=0.5)
    p   = Passage(text="Texas is named after a Native American tribe.")
    seg = Segment(
        text     = "Texas is named after a Native American tribe.",
        passage  = p,
        is_rel   = IsRelToken.RELEVANT,
        is_sup   = IsSuppToken.FULLY_SUPPORTED,
        is_useful= IsUsefulToken.SCORE_5,
        retrieve = RetrieveToken.YES,
    )
    s = score_segment(seg, cfg)
    assert s > 1.0  # fully supported + score 5 → high score


def test_example_critic_training_data() -> None:
    # illustrates: critic model trained on GPT-4-annotated (input, output, token) triples
    ex = CriticTrainingExample(
        input_prompt    = "How did US states get their names?",
        generated_text  = "Eleven states are named after an individual person.",
        retrieve_label  = RetrieveToken.YES,
        is_rel_label    = IsRelToken.RELEVANT,
        is_sup_label    = IsSuppToken.FULLY_SUPPORTED,
        is_useful_label = IsUsefulToken.SCORE_5,
    )
    assert ex.retrieve_label == RetrieveToken.YES


def test_example_no_retrieval_creative_task() -> None:
    # illustrates: open-ended tasks skip retrieval (§1, Fig. 1)
    output = SelfRAGOutput(segments=[
        Segment(
            text     = "My best summer vacation is when my family embarked on a road trip.",
            passage  = None,
            is_rel   = None,
            is_sup   = None,
            is_useful= IsUsefulToken.SCORE_4,
            retrieve = RetrieveToken.NO,
        )
    ])
    assert output.final_text().startswith("My best")


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: actual LM training loop — standard next-token cross-entropy; no new code insight
# uncovered: retriever implementation (BM25 / dense retrieval) — not the paper's contribution
# uncovered: GPT-4 prompting pipeline for critic data collection — prompt engineering detail
# uncovered: ICLR 2024 evaluation benchmarks (PopQA, ASQA, FactScore) — eval harness, not core concept
