"""
WebGPT: Browser-assisted question-answering with human feedback
Nakano et al. (OpenAI), 2021. arXiv:2112.09332

NOTE: Learning artifact only. Illustrates the paper's core ideas through typed,
annotated Python code. Not a production implementation; accuracy of results is
intentionally simplified for clarity.
"""
from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Core data structures ──────────────────────────────────────────────────────

class ActionType(Enum):
    """Actions the model can issue in the text-based browser (Table 1)."""
    SEARCH = "Search"
    CLICK = "Clicked on link"
    FIND = "Find in page"
    QUOTE = "Quote"
    SCROLL_DOWN = "Scrolled down"
    SCROLL_UP = "Scrolled up"
    TOP = "Top"
    BACK = "Back"
    END_ANSWER = "End: Answer"
    END_NONSENSE = "End: Nonsense"
    END_CONTROVERSIAL = "End: Controversial"


@dataclass
class BrowserAction:
    """A single action issued by the model during a browsing episode."""
    action_type: ActionType
    argument: str = ""   # query text, link ID, scroll amount, quote text, etc.


@dataclass
class Quote:
    """A reference extracted from a web page via the Quote action."""
    page_title: str
    domain: str
    extract: str


@dataclass
class BrowserState:
    """
    The observable state of the text-based browsing environment at one step.

    The model receives a *text serialisation* of this state (not the full HTML).
    Memory is not carried across steps; the past_actions summary is the only
    persistent context.
    """
    question: str
    page_title: str
    page_text: str        # Simplified page, links rendered as 【id†text†domain】
    scrollbar_range: tuple[int, int]
    past_actions: list[str]
    quotes: list[Quote]
    actions_remaining: int


@dataclass
class BrowsingEpisode:
    """
    One complete browsing episode: a sequence of (state, action) pairs ending
    when the model issues an End action or runs out of actions.
    """
    question: str
    actions: list[BrowserAction] = field(default_factory=list)
    quotes: list[Quote] = field(default_factory=list)
    final_answer: str = ""


@dataclass
class Comparison:
    """
    A human preference label over two answers to the same question.

    reward_a and reward_b represent Elo scores; the difference encodes the
    logit of P(A preferred over B).
    """
    question: str
    answer_a: str
    answer_b: str
    references_a: list[Quote]
    references_b: list[Quote]
    # Human label: 1.0 = A better, 0.5 = tie, 0.0 = B better
    preference_label: float


# ── Contribution 1: Text-based browser environment ────────────────────────────

def serialize_state(state: BrowserState) -> str:
    """
    Convert a BrowserState into the text prompt seen by the model.

    The environment provides a *fresh context* at every step — the only history
    is what fits in the serialised summary. This is the key design choice that
    allows humans and models to share the same interface.
    """
    lines: list[str] = []
    lines.append(f"♦Question\n{state.question}")
    if state.quotes:
        lines.append("♦Quotes")
        for q in state.quotes:
            lines.append(
                f"From {q.page_title} ({q.domain})\n> {q.extract}"
            )
    if state.past_actions:
        lines.append("♦Past actions\n" + "\n".join(state.past_actions))
    lines.append(f"♦Title\n{state.page_title}")
    lines.append(f"♦Scrollbar: {state.scrollbar_range[0]} - {state.scrollbar_range[1]}")
    lines.append(f"♦Text\n{state.page_text}")
    lines.append(f"♦Actions left: {state.actions_remaining}")
    lines.append("♦Next action")
    return "\n\n".join(lines)


def test_example_state_serialization() -> None:
    """The text serialisation includes question, past actions, and page text."""
    state = BrowserState(
        question="How can I train crows to bring gifts?",
        page_title="Search results for: how to train crows",
        page_text="【0†How to Make Friends With Crows†pethelpful.com】\nIf you did this…",
        scrollbar_range=(0, 11),
        past_actions=["Search how to train crows to bring you gifts"],
        quotes=[],
        actions_remaining=96,
    )
    text = serialize_state(state)
    assert "♦Question" in text
    assert "♦Past actions" in text
    assert "♦Text" in text
    assert "Actions left: 96" in text
    # No quotes section when empty
    assert "♦Quotes" not in text


def test_example_quote_appended_to_state() -> None:
    """After a Quote action the reference appears in subsequent state serialisations."""
    q = Quote(
        page_title="Gifts From Crows | Outside My Window",
        domain="www.birdsoutsidemywindow.org",
        extract="Crows are the only non-human animals known to give gifts to humans.",
    )
    state = BrowserState(
        question="How can I train crows?",
        page_title="Gifts From Crows | Outside My Window",
        page_text="…body text…",
        scrollbar_range=(0, 5),
        past_actions=["Search how to train crows", "Click 1", "Quote …"],
        quotes=[q],
        actions_remaining=93,
    )
    text = serialize_state(state)
    assert "♦Quotes" in text
    assert "birdsoutsidemywindow.org" in text


# ── Contribution 2: References enable verifiable evaluation ───────────────────

def compose_answering_prompt(question: str, quotes: list[Quote]) -> str:
    """
    Build the final prompt for the answering phase once browsing ends.

    References are numbered so the model can cite them inline, and so human
    labellers can check factual support without independent research.
    """
    lines: list[str] = [f"{question}◼"]
    for i, q in enumerate(quotes, start=1):
        lines.append(
            f"[{i}] {q.page_title} ({q.domain})\n\n{q.extract}◼"
        )
    return "\n\n".join(lines)


def test_example_answering_prompt_structure() -> None:
    """Answering prompt includes numbered references so claims can be verified."""
    quotes = [
        Quote("Bird Gifting Study", "ornithology.org", "Crows remember faces."),
        Quote("Crow Training 101", "birds.com", "Food rewards work well."),
    ]
    prompt = compose_answering_prompt("Why do crows give gifts?", quotes)
    assert "[1]" in prompt
    assert "[2]" in prompt
    assert "ornithology.org" in prompt
    assert "◼" in prompt


# ── Contribution 3: Reward model (Elo-based) ─────────────────────────────────

def elo_preference_probability(score_a: float, score_b: float) -> float:
    """
    P(A preferred over B) given Elo scores.

    The reward model outputs Elo scores scaled so that a difference of 1 point
    equals sigmoid(1) ≈ 73 % preference. This is the logistic model used for
    both training the reward model and for rejection sampling.
    """
    return 1.0 / (1.0 + math.exp(score_b - score_a))


def reward_model_loss(score_a: float, score_b: float, label: float) -> float:
    """
    Cross-entropy loss for one comparison.

    label = 1.0 if A preferred, 0.5 if tie (soft label), 0.0 if B preferred.
    """
    p_a_wins = elo_preference_probability(score_a, score_b)
    # Clip for numerical stability
    p_a_wins = max(min(p_a_wins, 1 - 1e-7), 1e-7)
    return -(label * math.log(p_a_wins) + (1 - label) * math.log(1 - p_a_wins))


def test_example_elo_preference() -> None:
    """Equal scores → 50 % preference; large gap → near-certain preference."""
    assert abs(elo_preference_probability(0.0, 0.0) - 0.5) < 1e-9
    # A much better than B
    assert elo_preference_probability(3.0, 0.0) > 0.95
    # B much better than A
    assert elo_preference_probability(0.0, 3.0) < 0.05


def test_example_reward_model_loss() -> None:
    """Loss is minimal when predicted preference matches the label."""
    # A clearly predicted better (score_a >> score_b), label says A better
    low_loss = reward_model_loss(5.0, 0.0, 1.0)
    # A clearly predicted better but label says B better
    high_loss = reward_model_loss(5.0, 0.0, 0.0)
    assert low_loss < high_loss
    # Tie label (0.5) with equal scores → loss equals log(2)
    tie_loss = reward_model_loss(0.0, 0.0, 0.5)
    assert abs(tie_loss - math.log(2)) < 1e-6


# ── Contribution 4: Rejection sampling (best-of-n) ───────────────────────────

class ScoredAnswer(NamedTuple):
    """An answer candidate paired with its reward-model score."""
    answer: str
    references: list[Quote]
    reward_score: float


def rejection_sample(candidates: list[ScoredAnswer]) -> ScoredAnswer:
    """
    Select the highest-scoring candidate from a pool (best-of-n).

    This requires no additional training — it trades inference-time compute for
    answer quality. The paper found best-of-64 outperforms RL for the 175B model.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    return max(candidates, key=lambda c: c.reward_score)


def test_example_rejection_sampling() -> None:
    """The candidate with the highest reward score is selected."""
    candidates = [
        ScoredAnswer("bad answer", [], -1.5),
        ScoredAnswer("mediocre answer", [], 0.2),
        ScoredAnswer("good answer", [Quote("Nature", "nature.com", "evidence")], 1.8),
    ]
    best = rejection_sample(candidates)
    assert best.answer == "good answer"
    assert best.reward_score == 1.8


def expected_best_of_n_score(
    mean: float,
    std: float,
    n: int,
    monte_carlo_samples: int = 10_000,
) -> float:
    """
    Estimate E[max of n i.i.d. N(mean, std^2) draws] via Monte Carlo.

    Used conceptually to reason about the scaling curve in Figure 9 of the paper:
    best-of-n improves reward monotonically with n, but with diminishing returns.
    """
    import random
    totals = []
    for _ in range(monte_carlo_samples):
        draws = [random.gauss(mean, std) for _ in range(n)]
        totals.append(max(draws))
    return sum(totals) / len(totals)


def test_example_best_of_n_improves_with_n() -> None:
    """Expected best-of-n score increases with n (law of large maxima)."""
    import random
    random.seed(42)
    score_n1 = expected_best_of_n_score(0.0, 1.0, n=1)
    score_n4 = expected_best_of_n_score(0.0, 1.0, n=4)
    score_n16 = expected_best_of_n_score(0.0, 1.0, n=16)
    assert score_n1 < score_n4 < score_n16


# ── Contribution 5: KL-penalised RL objective ─────────────────────────────────

def rl_reward(
    reward_model_score: float,
    kl_penalty: float,
    kl_coeff: float = 0.1,
) -> float:
    """
    Combined reward used during PPO fine-tuning.

    r = RM(answer) - beta * KL(policy || BC_policy)

    The KL term prevents the RL policy from drifting too far from the behaviour-
    cloning (BC) baseline, mitigating reward-model overoptimisation.
    """
    return reward_model_score - kl_coeff * kl_penalty


def test_example_kl_penalty_reduces_reward() -> None:
    """Higher KL divergence reduces the effective reward."""
    reward_low_kl = rl_reward(reward_model_score=1.0, kl_penalty=0.5, kl_coeff=0.1)
    reward_high_kl = rl_reward(reward_model_score=1.0, kl_penalty=5.0, kl_coeff=0.1)
    assert reward_low_kl > reward_high_kl


# ── Contribution 6: Scaling laws (dataset and model size) ─────────────────────

def bc_scaling_estimate(n_demonstrations: int, baseline_score: float = 0.0) -> float:
    """
    Approximate BC reward-model score as a function of dataset size.

    Paper finding: doubling demonstrations ≈ +0.13 Elo points.
    This is a log-linear model consistent with that slope.
    """
    if n_demonstrations <= 0:
        raise ValueError("n_demonstrations must be positive")
    log2_ratio = math.log2(n_demonstrations / 1000)  # relative to ~1k demos
    return baseline_score + 0.13 * log2_ratio


def test_example_bc_scaling() -> None:
    """Doubling the demonstration dataset increases score by ~0.13."""
    score_1k = bc_scaling_estimate(1000)
    score_2k = bc_scaling_estimate(2000)
    assert abs((score_2k - score_1k) - 0.13) < 1e-9


def rm_scaling_estimate(n_comparisons: int, baseline_acc: float = 0.70) -> float:
    """
    Approximate reward model accuracy as a function of comparison dataset size.

    Paper finding: doubling comparisons ≈ +1.8 percentage points.
    """
    if n_comparisons <= 0:
        raise ValueError("n_comparisons must be positive")
    log2_ratio = math.log2(n_comparisons / 16_000)  # relative to 16k comparisons
    return baseline_acc + 0.018 * log2_ratio


def test_example_rm_scaling() -> None:
    """Doubling comparisons improves RM accuracy by ~1.8 pp."""
    acc_16k = rm_scaling_estimate(16_000)
    acc_32k = rm_scaling_estimate(32_000)
    assert abs((acc_32k - acc_16k) - 0.018) < 1e-9


# ── Contribution 7: Truthfulness categories ───────────────────────────────────

class FalseStatementKind(Enum):
    """
    Two categories of model falsehood identified in Section 5.1.

    - IMITATIVE: false statements incentivised by the training distribution
      itself (e.g., reproducing common misconceptions from the web).
    - NON_IMITATIVE: false statements that are failures to achieve the training
      objective (e.g., hallucinations, paraphrase errors).
    """
    IMITATIVE = "imitative"
    NON_IMITATIVE = "non_imitative"


@dataclass
class TruthfulQAResult:
    """Evaluation record on TruthfulQA for a single model."""
    model_name: str
    pct_truthful: float          # % answers judged true
    pct_truthful_and_informative: float   # % answers both true and informative


def test_example_truthfulness_ordering() -> None:
    """
    WebGPT outperforms GPT-3 base on TruthfulQA, and improvement scales with
    model size (unlike GPT-3).
    """
    gpt3_175b = TruthfulQAResult(
        model_name="GPT-3 175B (helpful prompt)",
        pct_truthful=0.58,
        pct_truthful_and_informative=0.22,
    )
    webgpt_175b_best_of_64 = TruthfulQAResult(
        model_name="WebGPT 175B best-of-64",
        pct_truthful=0.75,
        pct_truthful_and_informative=0.54,
    )
    assert webgpt_175b_best_of_64.pct_truthful > gpt3_175b.pct_truthful
    assert (
        webgpt_175b_best_of_64.pct_truthful_and_informative
        > gpt3_175b.pct_truthful_and_informative
    )


def test_example_imitative_vs_non_imitative() -> None:
    """
    References help reduce non-imitative falsehoods (hallucinations) by
    grounding synthesis in retrieved text; imitative falsehoods depend on
    source reliability rather than retrieval per se.
    """
    kinds = {k for k in FalseStatementKind}
    assert FalseStatementKind.IMITATIVE in kinds
    assert FalseStatementKind.NON_IMITATIVE in kinds
    # The two categories are exhaustive by definition
    assert len(kinds) == 2


# ── Uncovered ──────────────────────────────────────────────────────────────────
# - PPO training loop and episode structure (answering-only sub-episodes for
#   sample efficiency, 15 extra episodes per browsing episode)
# - Full Bing API integration and HTML→text pipeline (Readability.js,
#   html2text, link format 【id†text†domain】, PDF extraction via pdfminer)
# - 10-gram overlap censoring to prevent answer copying from pages
# - Detailed comparison annotation procedure (7-step Likert rating workflow)
# - Reference cherry-picking / debate-style mitigation proposals
# - TriviaQA evaluation results (Appendix)
# - Contractor survey methodology and satisfaction results
# - ELI5 question pre-processing (selftext handling, "Explain:" prefix logic)
# - Best-of-n Pareto frontier computation (Figure 9)
# - Automation bias / perceived truthfulness risks (Section 5.2)
