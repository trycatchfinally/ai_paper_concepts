"""
Huang et al. (2022) — "Language Models as Zero-Shot Planners: Extracting Actionable Knowledge for Embodied Agents"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field


# ── VirtualHome Action Program ────────────────────────────────────────────────
# §2.1: VirtualHome represents activities as programs — sequences of textual action steps.
# Each step has the form: [ACTION] <arg> (id), e.g. [WALK] <living_room> (1)
# Paper uses 42 atomic actions. Each arg references a node in an environment graph.

ATOMIC_ACTIONS: frozenset[str] = frozenset({
    "walk", "find", "sit", "stand", "grab", "put", "put_in", "put_back",
    "open", "close", "switchon", "switchoff", "drink", "eat", "plug_in",
    "plug_out", "cut", "squeeze", "sleep", "wake_up", "watch", "read",
    "type", "push", "pull", "move", "point", "pour", "wash", "rinse",
    "scrub", "clean", "touch", "turn_to", "look_at", "lie", "run",
    "wipe", "drop", "vacuum", "shake", "brush_teeth",
})  # §2.1 + Appendix A.4: 42 atomic actions in VirtualHome


@dataclass(frozen=True)
class ActionStep:
    action: str          # one of ATOMIC_ACTIONS; paper format: [ACTION]
    argument: str        # object noun; e.g. "living_room", "fridge"
    obj_id: int = 1      # environment graph node id; default 1 for simplicity (§2.1)


@dataclass
class ActionProgram:
    task_name: str              # high-level task, e.g. "make breakfast"
    steps:     list[ActionStep]


# ── Two Language Models ───────────────────────────────────────────────────────
# §3 / Algorithm 1: the paper uses two distinct LM roles.
# Planning LM (LM_P): autoregressive; generates action plans from high-level tasks.
# Translation LM (LM_T): embedding model (RoBERTa); computes semantic similarity
# for mapping plan phrases to admissible environment actions.

@dataclass
class PlanningLM:
    name:        str    # e.g. "GPT-3", "Codex"
    n_samples:   int    # k samples drawn for selection (§3.1)
    temperature: float  # sampling temperature


@dataclass
class TranslationLM:
    name: str   # e.g. "RoBERTa"; produces sentence embeddings for cosine similarity


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """
    Semantic similarity between two embeddings (§3.2).
    Real implementation uses LM_T (e.g. RoBERTa) embeddings.
    """
    import math
    dot   = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


# ── Candidate Selection: Mean Log-Probability ────────────────────────────────
# §3.1: from k sampled plans, the plan with highest mean log-probability is selected.
# This is the "Vanilla <LM>" baseline selection strategy before semantic translation.

def mean_log_probability(token_log_probs: list[float]) -> float:
    """
    Mean log probability for a token sequence (§3.1 Equation for X*).
    Higher = more confident model output; used to select among k sampled plans.
    """
    if not token_log_probs:
        return float("-inf")
    return sum(token_log_probs) / len(token_log_probs)


# ── Admissible Action Parsing by Semantic Translation ────────────────────────
# §3.2: core contribution — map each generated plan step to the most semantically
# similar admissible action using LM_T embeddings + cosine similarity.
# Ranking score = cosine_sim(plan_phrase, action) + β * log_prob(plan_phrase).

@dataclass
class AdmissibleAction:
    action_step: ActionStep
    natural_language: str   # e.g. "walk to living room" for [WALK] <living_room>


def ranking_score(
    plan_phrase_emb:  list[float],   # LM_T embedding of generated plan phrase
    action_emb:       list[float],   # LM_T embedding of admissible action's NL form
    log_prob:         float,          # LM_P log probability of the plan phrase
    beta:             float = 0.5,
) -> float:
    """
    §3.2 (Algorithm 1): combined ranking score for mapping a plan phrase to an admissible action.
    score = C(LM_T(plan_phrase), LM_T(action)) + β * P(plan_phrase)
    where C is cosine similarity and P is mean log-probability under LM_P.
    """
    return cosine_similarity(plan_phrase_emb, action_emb) + beta * log_prob


def translate_to_admissible(
    plan_phrase:      str,
    admissible_acts:  list[AdmissibleAction],
    plan_phrase_emb:  list[float],
    action_embs:      list[list[float]],
    log_prob:         float,
    beta:             float = 0.5,
) -> AdmissibleAction:
    """
    Select the highest-ranking admissible action for a generated plan phrase (§3.2).
    In paper, step is appended to prompt for autoregressive generation (§3.3).
    """
    scores = [
        ranking_score(plan_phrase_emb, emb, log_prob, beta)
        for emb in action_embs
    ]
    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    return admissible_acts[best_idx]


# ── Autoregressive Trajectory Correction ─────────────────────────────────────
# §3.3: after each step is translated to an admissible action, it is appended
# to the prompt used by LM_P. This conditions future generation on the corrected
# (admissible) history rather than the raw LM output, anchoring it to the
# environment's action vocabulary.

@dataclass
class TrajectoryCorrector:
    planning_lm:      PlanningLM
    translation_lm:   TranslationLM
    admissible_acts:  list[AdmissibleAction]

    def build_prompt(self, task: str, example_task: str, example_plan: list[str],
                     executed_steps: list[AdmissibleAction]) -> str:
        """Construct the running prompt by concatenating example + corrected history (§3.3)."""
        lines: list[str] = [example_task]
        lines.extend(a.natural_language for a in executed_steps[:len(example_plan)])
        lines.append(task)
        lines.extend(a.natural_language for a in executed_steps)
        return "\n".join(lines)


# ── Dynamic Example Selection ──────────────────────────────────────────────────
# §3.4: improve knowledge extraction by selecting the most similar demonstration
# task from the demonstration set as the in-context example for the query task.
# Similarity measured by LM_T cosine similarity between task name embeddings.

@dataclass
class Demonstration:
    task_name:    str
    example_plan: list[str]   # natural language plan steps from the demonstration set


def find_similar_demo(
    query_emb:    list[float],
    demos:        list[Demonstration],
    demo_embs:    list[list[float]],
) -> Demonstration:
    """
    §3.4: select the demonstration T* that maximizes cosine_similarity(LM_T(T*), LM_T(query)).
    This replaces the fixed single example used in the vanilla LM baseline.
    """
    sims = [cosine_similarity(query_emb, emb) for emb in demo_embs]
    return demos[max(range(len(sims)), key=lambda i: sims[i])]


# ── Evaluation Metrics ────────────────────────────────────────────────────────
# §2.2: executability and correctness are the two evaluation axes.
# Executability: can the program be parsed and does it satisfy pre/post-conditions?
# Correctness: measured by LCS (longest common subsequence) vs. human annotations,
#              and by human judges on Mechanical Turk for main results.

def lcs_score(predicted: list[str], reference: list[str]) -> float:
    """
    §2.2: LCS-based match score, normalized by max program length.
    Proxy for semantic correctness when multiple human annotations are absent.
    """
    n, m = len(predicted), len(reference)
    if n == 0 or m == 0:
        return 0.0
    # standard DP for LCS length
    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if predicted[i - 1] == reference[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs_len = dp[n][m]
    return lcs_len / max(n, m)


# ── Key Results ───────────────────────────────────────────────────────────────
# §4.2 / §4.3: executability improves from 18% (vanilla LLM) to 79% (with all methods).
# This comes at some cost to correctness, per the human evaluation.

VANILLA_EXECUTABILITY     = 0.18   # §4.2: vanilla GPT-3 without translation
IMPROVED_EXECUTABILITY    = 0.79   # §4.3: with semantic translation + trajectory correction
EXECUTABILITY_IMPROVEMENT = IMPROVED_EXECUTABILITY - VANILLA_EXECUTABILITY  # +61%


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_action_program() -> None:
    # §2.1: illustrate the VirtualHome program format for "Relax on sofa"
    program = ActionProgram(
        task_name = "relax on sofa",
        steps = [
            ActionStep("walk",     "living_room"),
            ActionStep("walk",     "television"),
            ActionStep("switchon", "television"),
            ActionStep("find",     "sofa"),
            ActionStep("sit",      "sofa"),
            ActionStep("watch",    "television"),
        ],
    )
    assert all(s.action in ATOMIC_ACTIONS for s in program.steps)


def test_example_ranking_score() -> None:
    # §3.2: ranking score combines semantic similarity with log-probability
    plan_emb   = [0.9, 0.1]
    action_emb = [0.8, 0.2]
    score = ranking_score(plan_emb, action_emb, log_prob=-0.5, beta=0.5)
    assert isinstance(score, float)
    assert score > 0.0   # positive cosine similarity term dominates


def test_example_lcs_correctness() -> None:
    # §2.2: LCS score for a partially matching program
    predicted  = ["open_fridge", "grab_milk", "close_fridge", "pour_milk"]
    reference  = ["open_fridge", "grab_milk", "pour_milk", "drink_milk"]
    score = lcs_score(predicted, reference)
    assert 0.0 < score < 1.0   # partial match


def test_example_executability_gain() -> None:
    # §4.3: the proposed procedure improves executability from 18% to 79%
    assert IMPROVED_EXECUTABILITY > VANILLA_EXECUTABILITY
    assert abs(EXECUTABILITY_IMPROVEMENT - 0.61) < 0.01


def test_example_dynamic_example_selection() -> None:
    # §3.4: select the closest demonstration to the query task "make breakfast"
    demos = [
        Demonstration("cook pasta", ["boil water", "add pasta"]),
        Demonstration("make coffee", ["boil water", "add coffee"]),
    ]
    # toy embeddings: "make coffee" is closer to "make breakfast" in concept
    query_emb = [1.0, 0.0]
    demo_embs  = [[0.3, 0.9], [0.9, 0.1]]
    selected = find_similar_demo(query_emb, demos, demo_embs)
    assert selected.task_name == "make coffee"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GPT-3 / Codex sampling hyperparameters (Appendix A.1) — standard
#            temperature + nucleus sampling; not a contribution of this paper
# uncovered: VirtualHome environment physics and graph structure — third-party
#            infrastructure (Puig et al. 2018); not proposed in this paper
# uncovered: human evaluation protocol on Mechanical Turk (Appendix A.2) —
#            data collection design; no new algorithmic concept
# uncovered: fine-tuned baseline models — §4 compares to fine-tuned LMs; the
#            focus of the paper is the zero-shot/few-shot setting, not fine-tuning
