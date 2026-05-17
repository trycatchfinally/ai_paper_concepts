"""
Stiennon et al. (2020) — "Learning to summarize from human feedback"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Sequence


# ── The Core Problem: Metric Misalignment ────────────────────────────────────
# §1: summarization models are trained to maximize log-probability of reference
# summaries and evaluated with ROUGE — both are rough proxies for summary quality.
# Key misalignment: MLE objective does not distinguish important errors (hallucination)
# from trivial errors (synonym choice).  Paper shows optimizing human preferences
# directly produces substantially better summaries.

@dataclass
class SummarizationMetric:
    """Abstract metric used to evaluate summaries (§1)."""
    name:        str
    is_learned:  bool   # False = ROUGE, log-prob; True = learned reward model

    def score(self, post: str, summary: str) -> float:
        """Returns a scalar quality score for a summary given the post."""
        raise NotImplementedError


class ROUGEMetric(SummarizationMetric):
    """
    §4.4: ROUGE — the standard automatic metric for summarization evaluation.
    Paper finds: ROUGE has ~57% agreement with labelers when comparing supervised
    baselines, dropping to ~50% when comparing human-feedback models (worse than chance).
    """
    def __init__(self) -> None:
        super().__init__(name="ROUGE", is_learned=False)

    def score(self, post: str, summary: str) -> float:
        # Stub: real ROUGE computes n-gram overlap
        _ = post
        return float(len(summary)) / max(len(post), 1)  # placeholder


# ── Three-Step RLHF Pipeline ──────────────────────────────────────────────────
# §3.1: the methodology consists of three repeating steps:
#   1. Collect samples → send to humans for comparison
#   2. Train a reward model on human comparisons
#   3. Optimise a policy against the reward model (PPO)

@dataclass
class HumanComparison:
    """
    §3.3: one human judgment — which of two summaries is preferred for a given post.
    Paper: labeler-researcher agreement = 77% ± 2%; researcher-researcher = 73% ± 4%.
    """
    post:      str
    summary_a: str
    summary_b: str
    preferred: str   # "a" or "b"


@dataclass
class RewardModelConfig:
    """
    §3.4: the reward model (RM) is a transformer with a linear scalar head.
    Trained to predict log-odds of a summary being preferred (Bradley-Terry model).
    """
    model_size_params: int    # e.g. 1_300_000_000 for 1.3B
    base_model:        str    # e.g. "gpt3-1.3B-supervised"

    # At the end of training, RM outputs are normalized so reference summaries → mean 0
    normalise_outputs: bool = True


def reward_model_loss(
    r_theta: Callable[[str, str], float],  # r_θ(x, y): scalar reward
    comparisons: Sequence[HumanComparison],
) -> float:
    """
    §3.4: Bradley-Terry loss for reward model training.
    If human prefers y_i over y_j: loss = -log σ(r_θ(x, y_i) - r_θ(x, y_j))
    Stub: real impl uses full softmax over pairs; this illustrates the structure.
    """
    import math
    total = 0.0
    for cmp in comparisons:
        if cmp.preferred == "a":
            preferred_sum, other_sum = cmp.summary_a, cmp.summary_b
        else:
            preferred_sum, other_sum = cmp.summary_b, cmp.summary_a
        r_preferred = r_theta(cmp.post, preferred_sum)
        r_other     = r_theta(cmp.post, other_sum)
        # -log σ(r_preferred - r_other)
        diff  = r_preferred - r_other
        total += -math.log(1 / (1 + math.exp(-diff)) if diff < -500 else 1 / (1 + math.exp(-diff)))
    return total / max(len(comparisons), 1)


# ── PPO Policy with KL Penalty ────────────────────────────────────────────────
# §3.4: the RL policy is fine-tuned from the supervised baseline using PPO.
# The reward includes a KL term that penalizes divergence from the supervised
# policy — prevents reward hacking and stabilises training.
#
# R(x, y) = r_θ(x, y) - β * KL[π_RL(y|x) || π_SFT(y|x)]
#
# β controls the KL penalty; larger β → policy stays closer to supervised baseline.

@dataclass
class PPOPolicyConfig:
    """§3.4: configuration for the PPO fine-tuned policy."""
    model_size_params:  int
    kl_penalty_coeff:   float   # β — KL divergence penalty coefficient
    separate_value_net: bool    # paper: separate value function prevents destroying policy early

    # Paper: value function initialised to reward model weights
    init_value_from_rm: bool = True


def full_reward(
    rm_score: float,          # r_θ(x, y): output of the reward model
    kl_divergence: float,     # KL[π_RL || π_SFT] for this (post, summary) pair
    beta: float,              # KL penalty coefficient
) -> float:
    """
    §3.4: the complete reward signal used for PPO training.
    Serves two purposes: (1) entropy bonus to discourage mode collapse,
    (2) prevents generating summaries outside the reward model's training distribution.
    """
    return rm_score - beta * kl_divergence


# ── Reward Model Scaling and Over-Optimisation ────────────────────────────────
# §4.3: as KL divergence from the supervised policy increases, initial gains
# appear but eventually the reward model becomes anti-correlated with human preferences —
# a classic Goodhart's Law / reward over-optimisation pattern.

@dataclass
class OptimisationCurvePoint:
    """
    §4.3: one data point on the reward-model-optimisation curve.
    At light optimisation (small KL) the policy improves.
    At heavy optimisation (large KL) the reward model is gamed: RM score rises
    but human preference score falls.
    """
    kl_penalty_coeff:  float   # β — controls how much the policy can drift
    rm_score:          float   # predicted by the reward model
    human_preference:  float   # actual human preference vs reference summaries


def illustrate_overoptimisation(curve: list[OptimisationCurvePoint]) -> bool:
    """
    §4.3: true if the curve exhibits the characteristic inverted-U shape —
    human preference peaks before RM score peaks.
    Paper: this over-optimisation also occurs with ROUGE.
    """
    if len(curve) < 2:
        return False
    peak_human_idx = max(range(len(curve)), key=lambda i: curve[i].human_preference)
    peak_rm_idx    = max(range(len(curve)), key=lambda i: curve[i].rm_score)
    # Over-optimisation: human preference peaks before RM score
    return peak_human_idx < peak_rm_idx


# ── Dataset: TL;DR Reddit Summarisation ──────────────────────────────────────
# §3.2: the paper uses a filtered version of the TL;DR dataset (~123k Reddit posts).
# CNN/DM is used only for transfer evaluation — not for training.

@dataclass
class TLDRPost:
    """A single Reddit post with its human-written TL;DR (§3.2)."""
    subreddit:        str
    post_text:        str
    human_summary:    str   # the original TL;DR written by the post author
    token_count:      int   # filtered to 24–48 tokens to reduce length confounding

    def is_valid(self) -> bool:
        """§3.2: length filter applied to the TL;DR dataset."""
        return 24 <= self.token_count <= 48


# ── Quality Axes for Summary Evaluation ──────────────────────────────────────
# §4.1: labelers evaluate summaries on four axes using a 7-point Likert scale.

from enum import Enum

class QualityAxis(str, Enum):
    COVERAGE  = "coverage"   # how much important information is covered
    ACCURACY  = "accuracy"   # are statements in the summary actually in the post?
    COHERENCE = "coherence"  # how easy is the summary to read on its own?
    OVERALL   = "overall"    # overall quality


@dataclass
class SummaryEvaluation:
    """§4.1: a labeler's evaluation of one summary on all four axes."""
    summary:  str
    scores:   dict[QualityAxis, int]  # 1–7 Likert scale

    @property
    def overall_score(self) -> int:
        return self.scores.get(QualityAxis.OVERALL, 0)


# ── Transfer to CNN/DM ────────────────────────────────────────────────────────
# §4.2: human feedback models trained on Reddit TL;DR transfer to CNN/DM news
# articles without any fine-tuning — a key result showing generalisation.
# The 6.7B human feedback model nearly matches a 6.7B model fine-tuned on CNN/DM.

@dataclass
class TransferResult:
    """§4.2: summary quality when the model is applied to a new domain."""
    source_dataset:    str   # "TL;DR Reddit" — what the model was trained on
    target_dataset:    str   # "CNN/DM" — what it is being evaluated on
    model_description: str
    human_preference:  float  # % preferred over reference summaries


# ── Scalable Human Feedback Collection ───────────────────────────────────────
# §3.3: the paper's quality-control innovation — high labeler-researcher agreement.
# Two changes over prior work (Ziegler et al. 2019):
#   1. Offline (batch) feedback collection instead of online
#   2. Hands-on labeler training with regular monitoring

@dataclass
class LabelerAgreementStats:
    """§3.3: agreement statistics between labelers and researchers."""
    labeler_researcher_agreement: float   # 77% ± 2% in the paper
    researcher_researcher_agreement: float  # 73% ± 4% — inter-rater ceiling
    num_comparisons: int


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_reward_model_loss() -> None:
    # §3.4: compute the RM loss on a simple comparison pair
    r_theta: Callable[[str, str], float] = (
        lambda post, summary: 1.0 if "good" in summary else -1.0
    )
    comparisons = [
        HumanComparison(
            post="long reddit post...",
            summary_a="good summary",
            summary_b="bad summary",
            preferred="a",
        )
    ]
    loss = reward_model_loss(r_theta, comparisons)
    assert loss >= 0.0   # loss is non-negative


def test_example_full_reward_with_kl() -> None:
    # §3.4: RL reward = RM score minus KL penalty
    rm_score    = 0.8
    kl_div      = 0.2
    beta        = 0.1
    r = full_reward(rm_score, kl_div, beta)
    assert abs(r - (0.8 - 0.1 * 0.2)) < 1e-9  # = 0.78


def test_example_overoptimisation_detection() -> None:
    # §4.3: the Goodhart curve — RM score keeps rising but human preference peaks then falls
    curve = [
        OptimisationCurvePoint(kl_penalty_coeff=0.5, rm_score=0.1, human_preference=0.40),
        OptimisationCurvePoint(kl_penalty_coeff=0.2, rm_score=0.4, human_preference=0.55),
        OptimisationCurvePoint(kl_penalty_coeff=0.05, rm_score=0.7, human_preference=0.60),
        OptimisationCurvePoint(kl_penalty_coeff=0.01, rm_score=0.9, human_preference=0.45),
    ]
    assert illustrate_overoptimisation(curve)


def test_example_transfer_evaluation() -> None:
    # §4.2: demonstrate that a Reddit-trained model can be evaluated on CNN/DM
    result = TransferResult(
        source_dataset="TL;DR Reddit",
        target_dataset="CNN/DM",
        model_description="6.7B human feedback model",
        human_preference=0.87,   # nearly matches T5 fine-tuned on CNN/DM
    )
    assert result.human_preference > 0.8


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GPT-3 pretraining details (§3.4) — standard autoregressive LM
#            pretraining; not a new contribution here
# uncovered: TL;DR dataset filtering details (§A) — engineering choices to remove
#            low-quality posts; not conceptually central
# uncovered: ROUGE computation internals — standard n-gram overlap metric cited
#            to illustrate why automatic metrics fall short; not a contribution
# uncovered: Likert-scale labeler instructions (§C.5) — labeler management detail;
#            important for reproducibility but not for understanding the method
# uncovered: reward model bias toward length (§4.3) — observed empirically; the
#            fix (length-controlled analysis) is methodological, not algorithmic
