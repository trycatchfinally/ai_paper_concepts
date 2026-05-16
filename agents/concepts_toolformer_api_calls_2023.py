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
from typing import Optional

# ── API call representation ────────────────────────────────────────────────────

@dataclass
class APICall:
    """
    paper: API call tuple c = (a_c, i_c) where a_c is the API name and i_c is the input (§2)
    Linearized in text as:  <API> a_c(i_c) </API>
    With result as:         <API> a_c(i_c) -> r </API>
    In practice the paper uses [ ... ] tokens so no vocab changes are needed (§2 footnote).
    """
    api_name: str   # paper: a_c
    input:    str   # paper: i_c


@dataclass
class APICallWithResult:
    """paper: e(c, r) — linearized call including the returned result r (§2)"""
    call:   APICall
    result: str     # paper: r_i — single text sequence returned by the API


def linearize_call(c: APICall) -> str:
    """paper: e(c) = <API> a_c(i_c) </API>  (§2, eq. 1)"""
    return f"<API> {c.api_name}({c.input}) </API>"


def linearize_call_with_result(cr: APICallWithResult) -> str:
    """paper: e(c, r) = <API> a_c(i_c) -> r </API>  (§2, eq. 2)"""
    return f"<API> {cr.call.api_name}({cr.call.input}) -> {cr.result} </API>"


# ── Tools explored in the paper ───────────────────────────────────────────────

TOOLS: dict[str, str] = {
    # paper §3 — five tools, each addressable via text I/O
    "QA":          "question answering (Atlas retrieval-augmented LM)",
    "Wikipedia":   "BM25 retriever over KILT Wikipedia dump",
    "Calculator":  "four basic arithmetic operations, rounded to 2 decimal places",
    "Calendar":    "returns current date; takes no input",
    "MT":          "machine translation to English (NLLB-600M, fastText language detection)",
}


# ── Dataset generation pipeline ───────────────────────────────────────────────

@dataclass
class AnnotationPosition:
    """
    paper: position i where an API call is sampled; kept if p_M(<API> | P(x), x_{1:i-1}) > τ_s (§2)
    """
    index:       int    # token position i in x
    api_prob:    float  # p_i — probability model assigns to starting an API call here


@dataclass
class CandidateAPICall:
    """
    paper: up to m API call candidates sampled at each kept position (§2 §Sampling API Calls)
    """
    position: AnnotationPosition
    call:     APICall


@dataclass
class FilteredAPICall:
    """
    paper: an API call passes filtering if L_i^- - L_i^+ >= τ_f  (§2 §Filtering API Calls)
    L_i^+ = loss with (call + result) as prefix
    L_i^- = min(loss with no call, loss with call but empty result)
    """
    candidate:    CandidateAPICall
    result:       str
    loss_plus:    float   # paper: L_i^+
    loss_minus:   float   # paper: L_i^-  = min(L_i(ε), L_i(e(c_i, ε)))

    def passes(self, tau_f: float) -> bool:
        """paper: keep call iff the result actually reduces loss relative to not calling (§2 eq.)"""
        return (self.loss_minus - self.loss_plus) >= tau_f


@dataclass
class AugmentedText:
    """
    paper: x* = x_{1:i-1}, e(c_i, r_i), x_{i:n} — text with interleaved API calls (§2 §Model Finetuning)
    """
    original:  str
    augmented: str          # original text with filtered API calls inserted
    api_calls: list[FilteredAPICall] = field(default_factory=list)


# ── Weighted loss for position-sensitive filtering ─────────────────────────────

def weight_at_offset(t: int, decay: float = 0.2) -> float:
    """
    paper: w̃_t = max(0, 1 - 0.2*t); normalized so API calls affect nearby tokens more (§4)
    Ensures the loss signal privileges tokens that immediately follow the API insertion point.
    """
    return max(0.0, 1.0 - decay * t)


def weighted_loss(
    log_probs:    list[float],   # log p_M(x_j | prefix, x_{1:j-1}) for j = i..n
    start_offset: int = 0,
) -> float:
    """
    paper: L_i(z) = -Σ_{j=i}^{n} w_{j-i} * log p_M(x_j | z, x_{1:j-1})  (§2 eq.)
    """
    total_weight = sum(weight_at_offset(t) for t in range(len(log_probs)))
    if total_weight == 0.0:
        return 0.0
    return -sum(
        weight_at_offset(t) * lp
        for t, lp in enumerate(log_probs, start=start_offset)
    ) / total_weight


# ── Inference ─────────────────────────────────────────────────────────────────

@dataclass
class InferenceConfig:
    """
    paper: at inference, start API call if <API> is in top-k most likely tokens (§4 §Downstream Tasks)
    k=10 used to increase tool-use disposition; at most one API call per input.
    """
    top_k:            int = 10     # allow API start if <API> in top-k (k=1 = greedy)
    max_calls_per_seq: int = 1     # prevents loops; paper §4 footnote


def should_call_api(
    api_token_rank: int,
    cfg:            InferenceConfig,
) -> bool:
    """paper: call API if <API> token rank <= k  (§4, 'we let the model start an API call not
    just when <API> is the most likely token, but whenever it is one of the k most likely tokens')"""
    return api_token_rank <= cfg.top_k


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_api_call_linearization() -> None:
    # illustrates: how a calculator call looks in the augmented text stream
    call  = APICall(api_name="Calculator", input="27 + 4 * 2")
    with_result = APICallWithResult(call=call, result="35")
    assert "Calculator(27 + 4 * 2)" in linearize_call(call)
    assert "-> 35" in linearize_call_with_result(with_result)


def test_example_loss_filtering() -> None:
    # illustrates: an API call is kept only if it reduces future-token loss
    fc = FilteredAPICall(
        candidate  = CandidateAPICall(
            position = AnnotationPosition(index=5, api_prob=0.8),
            call     = APICall("QA", "Where was the Knights of Columbus founded?"),
        ),
        result     = "New Haven, Connecticut",
        loss_plus  = 1.2,    # loss when result is provided
        loss_minus = 2.5,    # loss without result (or empty result)
    )
    assert fc.passes(tau_f=0.5)   # 2.5 - 1.2 = 1.3 >= 0.5 → keep
    fc2 = FilteredAPICall(
        candidate  = fc.candidate,
        result     = "some unhelpful response",
        loss_plus  = 2.4,
        loss_minus = 2.5,
    )
    assert not fc2.passes(tau_f=0.5)   # 0.1 < 0.5 → discard


def test_example_position_weight_decay() -> None:
    # illustrates: weights decay so only nearby tokens drive the API-usefulness signal
    assert weight_at_offset(0) == 1.0
    assert weight_at_offset(5) == 0.0
    assert abs(weight_at_offset(3) - 0.4) < 1e-9


def test_example_calendar_tool_no_input() -> None:
    # illustrates: Calendar takes empty input; returns current date as plain text
    call = APICall(api_name="Calendar", input="")
    cr   = APICallWithResult(call=call, result="Today is Monday, January 30, 2023.")
    assert "Calendar()" in linearize_call(call)
    assert "January 30" in linearize_call_with_result(cr)


def test_example_inference_top_k() -> None:
    # illustrates: inference disposition increased by allowing API start within top-k
    cfg = InferenceConfig(top_k=10)
    assert should_call_api(api_token_rank=7, cfg=cfg)   # rank 7 <= 10 → call
    assert not should_call_api(api_token_rank=15, cfg=cfg)  # rank 15 > 10 → skip


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: actual sampling from M at annotation positions — LM decode loop, not new concept
# uncovered: heuristic filtering per tool (e.g., only texts with ≥3 numbers for Calculator) — implementation detail §4
# uncovered: CCNet dataset and GPT-J base model setup — experimental infrastructure
# uncovered: zero-shot downstream task evaluation (LAMA, math datasets, multilingual) — eval harness
# uncovered: scaling law analysis across model sizes — empirical curves, no code insight
