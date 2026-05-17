"""
Wang et al. (2023/2024) — "Boosting Language Models Reasoning with Chain-of-Knowledge Prompting"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import NamedTuple

import numpy as np

# ── Chain-of-Knowledge (CoK) Prompt Structure ─────────────────────────────────
# (§3.1 "Chain-of-Knowledge Prompting")
#
# CoK augments chain-of-thought (CoT) with two new components:
#   CoK-ET: Evidence Triples   — structured (subject, relation, object) triples
#   CoK-EH: Explanation Hints  — natural-language explanation of the evidence

class KnowledgeTriple(NamedTuple):
    subject: str    # e.g. "Derrick White"
    relation: str   # e.g. "isA"
    obj: str        # e.g. "basketball player"


class CoKPromptComponents(NamedTuple):
    query: str                          # Q̂_i: the test question
    evidence_triples: list[KnowledgeTriple]  # T̂_i: CoK-ET (§3.1)
    explanation_hints: str              # Ĥ_i: CoK-EH (§3.1)
    answer: str                         # Â_i: final answer


# ── Exemplar Construction ──────────────────────────────────────────────────────
# (§3.2 "Exemplars Construction")
#
# K labeled examples E = {(Q_i, T_i, H_i, A_i)}^K_{i=1} are constructed
# by: (1) zero-shot CoT to get rationale, (2) KB retrieval for candidate triples,
# (3) human annotators manually refine T_i.

def construct_cok_exemplar(
    query: str,
    kb_triples: list[KnowledgeTriple],
    zero_shot_rationale: str,
) -> CoKPromptComponents:
    """
    Illustrates the exemplar construction pipeline (§3.2).

    In the paper, step 1 uses "Let's think step by step" to get CoK-EH,
    and step 2 uses Pan et al. (2022) KB retrieval for CoK-ET candidates.
    Human annotators then finalize CoK-ET.
    """
    return CoKPromptComponents(
        query=query,
        evidence_triples=kb_triples,
        explanation_hints=zero_shot_rationale,
        answer="",   # to be filled by LLM at inference time
    )


def build_cok_prompt(
    exemplars: list[CoKPromptComponents],
    test_query: str,
) -> str:
    """
    Î_i = [E; Q̂_i]  — concatenate K exemplars with test query (§3.2 Eq.).

    This is the prompt fed to the LLM for generating CoK reasoning chains.
    """
    parts: list[str] = []
    for ex in exemplars:
        parts.append(f"Q: {ex.query}")
        for j, t in enumerate(ex.evidence_triples, 1):
            parts.append(f"Evidence triple {j}: ({t.subject}, {t.relation}, {t.obj})")
        parts.append(f"Explanation hints: {ex.explanation_hints}")
        parts.append(f"A: {ex.answer}")
        parts.append("")
    parts.append(f"Q: {test_query}")
    return "\n".join(parts)


# ── F²-Verification: Factuality ───────────────────────────────────────────────
# (§3.3 "F²-Verification" — Factuality Verification)

def exact_factuality(
    triple: KnowledgeTriple,
    kb: list[KnowledgeTriple],
) -> float:
    """
    f_v(r̂_ij | ŝ_ij, ô_ij, K) — exact verification strategy (§3.3).

    Returns 1.0 if (subject, relation, object) exists in KB, else 0.0.
    """
    return 1.0 if triple in kb else 0.0


def implicit_factuality_transe(
    subject_emb: np.ndarray,   # s^(r,c)_ij: subject projected into relation space r
    relation_emb: np.ndarray,  # r_c: prototype embedding of relation r
    obj_emb: np.ndarray,       # o^(r,c)_ij: object projected into relation space r
    alpha: float = 0.5,
) -> float:
    """
    TransR energy function for implicit factuality verification (§3.3).

    f_v = ||s + r_c - o||²_2 + α||r_c - r_ij||²_2

    Lower score → triple is more likely to be a true fact.
    Used when the triple is not explicitly in the KB.
    """
    entity_score = float(np.sum((subject_emb + relation_emb - obj_emb) ** 2))
    relation_score = float(np.sum((relation_emb - relation_emb) ** 2))  # prototype vs actual
    return entity_score + alpha * relation_score


def combined_factuality(
    triple: KnowledgeTriple,
    kb: list[KnowledgeTriple],
    subject_emb: np.ndarray,
    relation_emb: np.ndarray,
    obj_emb: np.ndarray,
    max_energy: float = 10.0,
) -> float:
    """
    Joint exact + implicit factuality (§3.3 "We join the two strategies").

    If triple in KB: exact score 1.0.
    Otherwise: implicit TransR score normalised to [0,1].
    """
    if triple in kb:
        return exact_factuality(triple, kb)
    energy = implicit_factuality_transe(subject_emb, relation_emb, obj_emb)
    # Convert energy to confidence: lower energy → higher factuality score
    return float(math.exp(-energy / max_energy))


# ── F²-Verification: Faithfulness ─────────────────────────────────────────────
# (§3.3 "Faithfulness Verification")

def faithfulness_simcse(
    explanation_hint: np.ndarray,  # Ĥ_i: explanation hint embedding
    combined_context: np.ndarray,  # Ĥ'_i = [Q̂_i; T̂_i; Â_i] embedding
) -> float:
    """
    f_u(Ĥ_i | Ĥ'_i = [Q̂_i; T̂_i; Â_i]) = SimCSE(Ĥ_i, Ĥ'_i)  (§3.3).

    Measures semantic similarity between the explanation hint and the
    concatenated context (query + triples + answer).  High similarity → faithful.
    SimCSE is a contrastive sentence encoder; here we use cosine similarity.
    """
    hn = explanation_hint / (float(np.linalg.norm(explanation_hint)) + 1e-9)
    cn = combined_context  / (float(np.linalg.norm(combined_context))  + 1e-9)
    return float(np.dot(hn, cn))  # cosine similarity ∈ [-1, 1]; treat as ∈ [0, 1]


# ── Reliability Score ──────────────────────────────────────────────────────────
# (§3.3 Eq. 1 — combined reliability score)

def reliability_score(
    factuality_scores: list[float],   # f_v for each evidence triple
    faithfulness_score: float,        # f_u for the explanation hint
    gamma: float = 0.5,               # γ balancing factor (default 0.5 in paper)
) -> float:
    """
    C_i = γ · (1/|T̂_i|) · Σ f_v(ŝ_ij, r̂_ij, ô_ij | K) + (1-γ) · f_u(Ĥ_i | Ĥ'_i)

    (§3.3 Eq. 1)

    Combined reliability estimate over both factuality and faithfulness.
    """
    if not factuality_scores:
        avg_factuality = 0.0
    else:
        avg_factuality = sum(factuality_scores) / len(factuality_scores)
    return gamma * avg_factuality + (1.0 - gamma) * faithfulness_score


# ── Rethinking Algorithm ───────────────────────────────────────────────────────
# (§3.4 "Rethinking Process" — Algorithm 1)

class RethinkingState(NamedTuple):
    query: str
    current_triples: list[KnowledgeTriple]
    current_answer: str
    reliability: float
    iteration: int


def rethinking_step(
    state: RethinkingState,
    kb: list[KnowledgeTriple],
    theta: float,
    correction_triples: list[KnowledgeTriple],
) -> RethinkingState:
    """
    One iteration of Algorithm 1 (§3.4 "Rethinking Process").

    If reliability < θ: inject corrected triples and re-prompt.
    Here we simulate the injection step; in the paper the LLM re-generates.
    """
    if state.reliability >= theta:
        return state  # Line 7-10: reliable → keep answer

    # Line 12: inject correct triples for unreliable evidence
    updated_triples = list(state.current_triples)
    for fix in correction_triples:
        if fix not in updated_triples:
            updated_triples.append(fix)

    # Simulate improved reliability after correction (in practice: re-query LLM)
    new_reliability = min(1.0, state.reliability + 0.2)
    return RethinkingState(
        query=state.query,
        current_triples=updated_triples,
        current_answer=state.current_answer,
        reliability=new_reliability,
        iteration=state.iteration + 1,
    )


def rethinking_loop(
    initial_state: RethinkingState,
    kb: list[KnowledgeTriple],
    theta: float,
    max_iterations: int,
    correction_triples: list[KnowledgeTriple],
) -> RethinkingState:
    """
    Full rethinking loop from Algorithm 1 (§3.4).

    Continues until reliability ≥ θ or max_iterations reached.
    Final answer uses the highest-reliability iteration.
    """
    state = initial_state
    best = state
    for _ in range(max_iterations):
        if state.reliability >= theta:
            break
        state = rethinking_step(state, kb, theta, correction_triples)
        if state.reliability > best.reliability:
            best = state
    return best  # Line 15-17: return answer with highest reliability score


# ── Reasoning Task Types ────────────────────────────────────────────────────────
# (§4.1 "Tasks and Datasets" — five task categories evaluated)

TASK_DATASETS: dict[str, list[str]] = {
    "commonsense_factual": ["CommonsenseQA", "StrategyQA", "OpenBookQA", "ARC-c"],
    "sports_factual":      ["Sports"],
    "symbolic":            ["LastLetterConcat", "CoinFlip"],
    "arithmetic":          ["GSM8K", "SVAMP", "AQuA", "MultiArith"],
    "boolean":             ["BoolQ"],
}


def last_letter_concat(words: list[str]) -> str:
    """
    Last Letter Concatenation task (§4.1 "Symbolic reasoning").

    CoK represents this symbolically: ("system", "last_letter", "m")
    gives structured evidence that supports concatenating last letters.
    """
    return "".join(w[-1] for w in words if w)


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_cok_prompt_construction() -> None:
    """Verify exemplar structure is preserved in CoK prompt."""
    kb: list[KnowledgeTriple] = [
        KnowledgeTriple("Joao Moutinho", "isA", "soccer player"),
        KnowledgeTriple("out at third", "isPartOf", "baseball"),
    ]
    ex = construct_cok_exemplar(
        query="Is 'Joao Moutinho was out at third' plausible?",
        kb_triples=kb,
        zero_shot_rationale="Out at third is baseball; Moutinho plays soccer.",
    )
    assert len(ex.evidence_triples) == 2
    prompt = build_cok_prompt([ex._replace(answer="No")], "Is X plausible?")
    assert "Joao Moutinho" in prompt
    assert "Q: Is X plausible?" in prompt


def test_exact_factuality() -> None:
    kb: list[KnowledgeTriple] = [KnowledgeTriple("Derrick White", "isA", "basketball player")]
    triple_in    = KnowledgeTriple("Derrick White", "isA", "basketball player")
    triple_not   = KnowledgeTriple("Derrick White", "isA", "hockey player")
    assert exact_factuality(triple_in,  kb) == 1.0
    assert exact_factuality(triple_not, kb) == 0.0


def test_reliability_score_bounds() -> None:
    score = reliability_score(
        factuality_scores=[1.0, 0.8, 0.9],
        faithfulness_score=0.85,
        gamma=0.5,
    )
    assert 0.0 <= score <= 1.0


def test_reliability_pure_factual() -> None:
    # All perfect factuality + perfect faithfulness → score = 1.0
    score = reliability_score([1.0, 1.0], faithfulness_score=1.0, gamma=0.5)
    assert math.isclose(score, 1.0, rel_tol=1e-5)


def test_rethinking_loop() -> None:
    initial = RethinkingState(
        query="Is X plausible?",
        current_triples=[KnowledgeTriple("X", "isA", "wrong")],
        current_answer="Yes",
        reliability=0.3,
        iteration=1,
    )
    corrections = [KnowledgeTriple("X", "isA", "correct")]
    final = rethinking_loop(initial, kb=[], theta=0.8, max_iterations=5,
                            correction_triples=corrections)
    assert final.reliability >= 0.3   # must not decrease
    assert final.iteration >= initial.iteration


def test_last_letter_concat() -> None:
    assert last_letter_concat(["system", "ABC"]) == "mC"
    assert last_letter_concat([]) == ""


def test_faithfulness_cosine() -> None:
    rng = np.random.default_rng(42)
    dim = 8
    v = rng.standard_normal(dim)
    # Identical vectors → perfect faithfulness ≈ 1.0
    score = faithfulness_simcse(v, v)
    assert math.isclose(score, 1.0, rel_tol=1e-5)
    # Opposite vectors → negative faithfulness
    score_opp = faithfulness_simcse(v, -v)
    assert score_opp < 0.0


def test_task_datasets_complete() -> None:
    # All five task types from §4.1 are represented
    assert len(TASK_DATASETS) == 5
    assert "commonsense_factual" in TASK_DATASETS
    assert "arithmetic" in TASK_DATASETS


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: LLM inference calls (ŷ_i^k = argmax P(y|...)) — requires live API access
# uncovered: TransR projection matrix M_r training — gradient-based; needs optimizer
# uncovered: SimCSE sentence encoder — requires pretrained transformer model
# uncovered: KB construction pipeline (Pan et al. 2022 six-domain retrieval) — external system
# uncovered: self-consistency voting (§4.1 CoK + SC) — requires multiple LLM samples
