"""
Schick et al. (2023) — "Toolformer: Language Models Can Teach Themselves to Use Tools"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field


# ── API Call Representation ───────────────────────────────────────────────────
# §Approach: an API call c = (a_c, i_c) where a_c is the API name, i_c is the input.
# Linearized forms (using special tokens):
#   Without result: "[  a_c(i_c) ]"
#   With result:    "[  a_c(i_c) -> r_c ]"
# Special tokens → avoid modifying LM vocabulary by mapping to existing token sequences.

@dataclass(frozen=True)
class APICall:
    api_name: str    # a_c: e.g. "Calculator", "QA", "WikiSearch", "MT", "Calendar"
    input:    str    # i_c: the argument passed to the API; text-serialized


@dataclass(frozen=True)
class APIResult:
    call:   APICall
    result: str   # r_c: API return value; always a text sequence


def linearize_call(call: APICall) -> str:
    """Linearized API call without result (§Approach). Format: '[ api(input) ]'."""
    return f"[ {call.api_name}({call.input}) ]"


def linearize_call_with_result(ar: APIResult) -> str:
    """Linearized API call with result (§Approach). Format: '[ api(input) -> result ]'."""
    return f"[ {ar.call.api_name}({ar.call.input}) -> {ar.result} ]"


# ── Five Tools ────────────────────────────────────────────────────────────────
# §Tools: Toolformer is trained on five tools, each addressing a different LM limitation.

SUPPORTED_TOOLS: list[str] = [
    "QA",           # retrieval-augmented QA; factoid question answering (Atlas model)
    "WikiSearch",   # BM25 retriever over KILT Wikipedia dump; broader context
    "Calculator",   # 4 basic arithmetic operations; results rounded to 2 decimal places
    "Calendar",     # returns current date; no input required; addresses temporal awareness
    "MT",           # NLLB 600M; translates any language to English; 200 languages
]


# ── Three-Stage Self-Supervised Training ─────────────────────────────────────
# §Approach (Figure 2): Toolformer's training has three stages.
# 1. Sampling: use in-context learning to annotate texts with candidate API calls.
# 2. Filtering: keep only calls that reduce LM perplexity on future tokens.
# 3. Finetuning: finetune the LM on the augmented dataset D*.

# ── Stage 1: Sampling Candidate API Calls ────────────────────────────────────
# §Approach: for each text x = x_1 ... x_n, compute the probability of inserting
# an API call token at each position i. Only positions i where p_i > τ_s are kept.
# Then sample up to m candidate calls from M given [P(e), x_1..x_{i-1}, <API>] as prefix.

@dataclass
class SamplingConfig:
    threshold_tau_s: float   # probability threshold for candidate positions
    max_positions:   int     # k: max API calls to sample per text
    n_samples:       int     # m: number of candidate API call texts to sample per position
    # paper uses temperature sampling; not greedy — want diverse candidate calls


def candidate_positions(
    token_probs_for_api_start: list[float],
    tau_s: float,
    max_k: int,
) -> list[int]:
    """
    §Approach: find positions where p_i > τ_s; keep top-k if more found (§Approach §Sampling).
    token_probs_for_api_start[i] = p_M(<API> | P(e), x_{1:i-1})
    """
    eligible = [(p, i) for i, p in enumerate(token_probs_for_api_start) if p > tau_s]
    eligible.sort(reverse=True)
    return [i for _, i in eligible[:max_k]]


# ── Stage 2: Filtering via Perplexity Reduction ──────────────────────────────
# §Approach: for a candidate API call at position i with result r_i, compare:
#   L_i^+ = weighted cross-entropy loss when [call + result] is given as prefix
#   L_i^- = min(loss without any call, loss with call but no result)
# Keep the API call if L_i^- - L_i^+ >= τ_f  (i.e., result reduces loss by at least τ_f).

@dataclass
class FilteringConfig:
    threshold_tau_f:  float   # minimum required loss reduction to keep an API call
    # paper uses τ_f tuned per-tool; tighter threshold → fewer but higher-quality calls


def is_helpful(
    loss_with_result:    float,   # L_i^+: loss when API result is given as prefix
    loss_without_result: float,   # L_i^-: min(loss_no_call, loss_call_no_result)
    tau_f:               float,
) -> bool:
    """
    §Approach (filtering criterion): API call is helpful iff L^- - L^+ >= τ_f.
    This ensures the result, not just the call structure, helps predict future tokens.
    """
    return loss_without_result - loss_with_result >= tau_f


def weighted_loss(
    log_probs:   list[float],   # log p_M(x_j | prefix, x_{1:j-1}) for j=i..n
    weights:     list[float],   # w_t = max(0, 1 - 0.2*t); downweights distant tokens
) -> float:
    """
    §Approach: weighted cross-entropy loss L_i(prefix).
    Weight function w_t = max(0, 1 - 0.2*t) ensures nearby tokens matter most (§Experiments).
    """
    total = 0.0
    for lp, w in zip(log_probs, weights):
        total -= w * lp   # cross-entropy = -log prob, weighted
    return total


def positional_weight(t: int) -> float:
    """§Experiments weighting function: w_t = max(0, 1 - 0.2*t) for token offset t from API call."""
    return max(0.0, 1.0 - 0.2 * t)


# ── Stage 3: Finetuning on Augmented Dataset D* ───────────────────────────────
# §Approach: after filtering, API calls are inserted at positions i in the original text.
# New sequence: x* = x_1..x_{i-1}, e(c_i, r_i), x_i..x_n
# D* = all original texts with filtered API calls merged in.
# Finetuning objective: standard language modeling on D* (same objective as pretraining).

@dataclass
class AugmentedText:
    original: str                   # x: original text sequence
    api_insertions: list[tuple[int, APIResult]]  # (position, result) pairs, in order


def build_augmented_sequence(aug: AugmentedText) -> str:
    """
    §Approach: reconstruct augmented text x* from original and sorted API insertions.
    In practice the model is finetuned on these sequences using standard cross-entropy.
    """
    result = aug.original
    # Insert from rightmost position to avoid offset shifts
    for pos, api_result in sorted(aug.api_insertions, reverse=True):
        call_text = linearize_call_with_result(api_result)
        result    = result[:pos] + call_text + result[pos:]
    return result


# ── Inference-Time Decoding ───────────────────────────────────────────────────
# §Approach (last paragraph): during decoding, the model generates until it emits "->",
# signaling it expects an API result. At that point, decoding is interrupted, the API
# is called, the result is inserted, and decoding resumes after "->result]".

class DecodingState(str):
    NORMAL      = "normal"    # standard token generation
    AWAITING_RESULT = "awaiting_result"  # model generated "->"; waiting for API response


def decide_decoding_state(last_generated_token: str) -> str:
    """
    §Approach: switch to AWAITING_RESULT when model emits "->", indicating API call boundary.
    """
    if last_generated_token.strip() == "->":
        return DecodingState.AWAITING_RESULT
    return DecodingState.NORMAL


# ── Heuristic Pre-filtering ───────────────────────────────────────────────────
# §Experiments: to reduce annotation cost, heuristics restrict which texts are
# considered for each API. Only texts containing ≥3 numbers are considered for
# the Calculator tool. Similar heuristics apply to other tools.

def passes_calculator_heuristic(text: str) -> bool:
    """
    §Experiments: only consider texts with ≥3 numbers for Calculator API annotation.
    Heuristics reduce the annotation cost without affecting final model quality.
    """
    import re
    numbers = re.findall(r"\b\d+\.?\d*\b", text)
    return len(numbers) >= 3


# ── Key Result ────────────────────────────────────────────────────────────────
# §Experiments: Toolformer (GPT-J 6.7B) outperforms GPT-3 (175B) on downstream
# tasks zero-shot, while retaining core language modeling abilities (perplexity
# on CCNet and WikiText-103 is not degraded by finetuning).

TOOLFORMER_MODEL  = "GPT-J 6.7B finetuned on D*"
BASELINE_MODEL    = "GPT-3 175B (zero-shot)"
CLAIM             = "Toolformer matches or beats GPT-3 at ~26x fewer parameters via tool use"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_api_call_linearization() -> None:
    # §Approach: illustrate special-token encoding of an API call with and without result
    call = APICall("Calculator", "3 * 4")
    ar   = APIResult(call, "12")
    without = linearize_call(call)
    with_r  = linearize_call_with_result(ar)
    assert "Calculator(3 * 4)" in without
    assert "-> 12"             in with_r


def test_example_perplexity_filter() -> None:
    # §Approach: keep API call only when it reduces loss by >= τ_f
    tau_f = 1.0
    # helpful case: result halves the loss
    assert     is_helpful(loss_with_result=1.5, loss_without_result=3.0, tau_f=tau_f)
    # unhelpful: result doesn't help
    assert not is_helpful(loss_with_result=2.9, loss_without_result=3.0, tau_f=tau_f)


def test_example_positional_weights() -> None:
    # §Experiments weighting: w_t = max(0, 1 - 0.2*t)
    # Tokens immediately after the API call (t=0) have weight 1.0; weight decays to 0 at t=5
    assert positional_weight(0) == 1.0
    assert positional_weight(5) == 0.0    # max(0, 1 - 1.0) = 0
    assert abs(positional_weight(3) - 0.4) < 1e-9    # max(0, 1 - 0.6)


def test_example_calculator_heuristic() -> None:
    # §Experiments: texts with ≥3 numbers are candidates for Calculator annotation
    assert     passes_calculator_heuristic("If 3 people each buy 4 items at $5 each, ...")
    assert not passes_calculator_heuristic("The weather today was pleasant and mild.")


def test_example_candidate_positions() -> None:
    # §Approach: find positions where the model assigns high probability to starting an API call
    probs = [0.01, 0.05, 0.80, 0.02, 0.75, 0.10]
    positions = candidate_positions(probs, tau_s=0.5, max_k=2)
    assert 2 in positions   # 0.80 > 0.5
    assert 4 in positions   # 0.75 > 0.5
    assert len(positions)  == 2


def test_example_augmented_text_construction() -> None:
    # §Approach: show how an API call is inserted into the original text to form x*
    original = "The product of 3 and 4 is 12."
    aug = AugmentedText(
        original        = original,
        api_insertions  = [(24, APIResult(APICall("Calculator", "3 * 4"), "12"))],
    )
    result = build_augmented_sequence(aug)
    assert "Calculator(3 * 4)" in result


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: tool-specific prompt templates (Appendix) — human-authored few-shot
#            examples showing how to call each API; data, not conceptual structure
# uncovered: Atlas QA model internals — external retrieval-augmented LM used as
#            the QA tool; not part of Toolformer's contribution
# uncovered: per-tool τ_s and τ_f threshold selection (Appendix) — empirical
#            calibration values; tuned per tool to ensure sufficient training signal
# uncovered: language modeling perplexity evaluation (§Experiments §LM quality) —
#            confirms Toolformer doesn't degrade base LM ability; important negative
#            result but not a computational structure to model
