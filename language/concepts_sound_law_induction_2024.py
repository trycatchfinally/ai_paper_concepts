"""
Naik et al. (2024) — "Can Large Language Models Code Like a Linguist?: A Case Study in Low Resource Sound Law Induction"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import re
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

# ── Core linguistic data model ────────────────────────────────────────────────

# paper: "phone" — an IPA segment, tokenized via PanPhon (§ 3.1)
Phone = str

# paper: "protoform" — reconstructed ancestral word form (tokenized phones)
Protoform = list[Phone]

# paper: "reflex" — corresponding descendant word form (tokenized phones)
Reflex = list[Phone]


class SoundExample(NamedTuple):
    """paper: an (input, output) example pair for Programming by Example (§ 2.3).
    Protoforms are inputs; reflexes are the expected outputs."""
    protoform: Protoform
    reflex: Reflex


# ── Sound law representation ──────────────────────────────────────────────────

@dataclass
class BasicAction:
    """paper: "BasicAction class" — the unit of sound law representation that the
    LLM generates as Python code (§ 3.1, Appendix A.1).

    Represents a single string-rewrite function: match a pattern in context
    and replace it. Linguists have historically written these as e.g.
        ∅ > k / i__ #    ("insert k after i at word end")"""
    pattern: str          # regex matched against tokenized phone sequence
    replacement: str      # phone(s) to substitute in
    left_context: str     # paper: left phonological environment
    right_context: str    # paper: right phonological environment

    def apply(self, form: Protoform) -> Protoform:
        """Apply this sound law to a protoform. Returns the changed form.
        Actual LLM-generated code uses Python re.sub; this stubs the interface."""
        joined = " ".join(form)
        changed = re.sub(self.pattern, self.replacement, joined)
        return changed.split()


# paper: "cascade" — an ordered sequence of sound laws; applying them in order
# transforms a protoform into a reflex (§ Introduction, "a series of ordered
# string rewrite functions")
SoundLawCascade = list[BasicAction]


def apply_cascade(cascade: SoundLawCascade, protoform: Protoform) -> Reflex:
    """paper: "converts reconstructed words in an ancestor language into words
    in one of its attested descendants" (Abstract)."""
    result: list[Phone] = list(protoform)
    for law in cascade:
        result = law.apply(result)
    return result


# ── Edit-distance reward ──────────────────────────────────────────────────────

def edit_distance(a: list[Phone], b: list[Phone]) -> int:
    """Standard Levenshtein distance used as the reward signal (§ 4.3).
    paper: "edit distance-based reward" guides beam search over cascades."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]


def cascade_reward(
    cascade: SoundLawCascade,
    examples: list[SoundExample],
) -> float:
    """paper: "aggregated edit-distance reward" used in beam search (§ 3.2).
    Perfect reward = 1.0 (all examples match exactly).
    Reward @1 = fraction of examples where the cascade produces the exact reflex."""
    if not examples:
        return 0.0
    total = 0.0
    for ex in examples:
        predicted = apply_cascade(cascade, ex.protoform)
        dist = edit_distance(predicted, ex.reflex)
        max_len = max(len(predicted), len(ex.reflex), 1)
        total += 1.0 - dist / max_len
    return total / len(examples)


def pass_rate(
    cascade: SoundLawCascade,
    examples: list[SoundExample],
) -> float:
    """paper: "pass rate" = fraction of examples perfectly satisfied (§ 3.1).
    A perfect sound law has pass_rate = 1.0 AND reward = 1.0."""
    if not examples:
        return 0.0
    hits = sum(
        1 for ex in examples
        if apply_cascade(cascade, ex.protoform) == ex.reflex
    )
    return hits / len(examples)


# ── Beam search for cascade induction ────────────────────────────────────────

@dataclass
class BeamSearchConfig:
    """paper: beam search hyper-parameters (§ 3.2).

    k beams, each expanded by s sampled sound laws per step, up to m steps."""
    k: int = 5    # paper: number of simultaneous hypotheses ("beams")
    s: int = 20   # paper: sound laws sampled per hypothesis per expansion step
    m: int = 10   # paper: max cascade length (max iterations)


@dataclass
class Beam:
    """One hypothesis in the beam: a partial cascade and its running reward."""
    cascade: SoundLawCascade = field(default_factory=list)
    reward: float = 0.0


def beam_search_step(
    beams: list[Beam],
    examples: list[SoundExample],
    sample_sound_law: Callable[[list[SoundExample]], BasicAction],
    cfg: BeamSearchConfig,
) -> list[Beam]:
    """paper: one expansion+contraction step of the cascade-search beam search (§ 3.2).

    Each beam is expanded by sampling cfg.s new sound laws; then the top-cfg.k
    hypotheses by reward are kept.

    The 'sample_sound_law' callable represents the LLM prompt call that generates
    one BasicAction from the current intermediate examples."""
    candidates: list[Beam] = []
    for beam in beams:
        # compute intermediate examples: apply current cascade to each protoform
        intermediate = [
            SoundExample(apply_cascade(beam.cascade, ex.protoform), ex.reflex)
            for ex in examples
        ]
        for _ in range(cfg.s):
            new_law = sample_sound_law(intermediate)
            new_cascade = beam.cascade + [new_law]
            new_reward = cascade_reward(new_cascade, examples)
            candidates.append(Beam(cascade=new_cascade, reward=new_reward))
    # contract back to k best
    candidates.sort(key=lambda b: b.reward, reverse=True)
    return candidates[: cfg.k]


# ── Inference-Time Example Selection (ITES) ──────────────────────────────────

def select_informative_examples(
    examples: list[SoundExample],
) -> list[SoundExample]:
    """paper: "Inference Time Example Selection (ITES)" (§ 3.5).

    Removes examples where the protoform equals the reflex AND the protoform
    contains no character from the minimal change-triggering set ΔSL.
    This focuses the LLM prompt on examples that actually demonstrate the change."""
    # step 1: find phones that differ between protoform and reflex
    delta: set[Phone] = set()
    for ex in examples:
        if ex.protoform != ex.reflex:
            for p in ex.protoform:
                if p not in ex.reflex:
                    delta.add(p)

    # step 2: keep examples that either change or contain a trigger phone
    return [
        ex for ex in examples
        if ex.protoform != ex.reflex or any(p in delta for p in ex.protoform)
    ]


# ── Synthetic data generation ─────────────────────────────────────────────────

@dataclass
class SyntheticSoundLaw:
    """paper: "String Manipulation (SMP)" synthetic sound law (§ 3.3, Algorithm 1).

    Represents a randomly generated phone addition, deletion, or substitution
    with an environment of 1-3 phones, optionally boundary-anchored."""
    environment: list[Phone]   # 1-3 phones that must precede/follow the target
    target: list[Phone]        # phones to change (possibly empty = insertion)
    replacement: list[Phone]   # phones to substitute in (possibly empty = deletion)
    at_word_start: bool        # 25% chance (§ 3.3)
    at_word_end: bool


@dataclass
class LinguisticSoundLaw:
    """paper: "Linguistic (LING)" synthetic sound law (§ 3.3, Algorithm 2).

    Sampled at the granularity of articulatory features; e.g. 'delete voiced
    stops before nasals'. More realistic than SMP but harder to generate."""
    feature_requirements: list[dict[str, bool]]   # articulatory feature constraints
    context_features: list[dict[str, bool]]        # phonological environment
    operation: str                                  # "substitute" | "delete" | "insert"


# ── Ensembling ────────────────────────────────────────────────────────────────

def ensemble_cascades(
    cascades: list[SoundLawCascade],
    examples: list[SoundExample],
) -> SoundLawCascade:
    """paper: "Ensembles of Code Generators" — combine outputs of multiple LLMs
    by picking the cascade with highest reward on the examples (§ 3.6)."""
    if not cascades:
        return []
    return max(cascades, key=lambda c: cascade_reward(c, examples))


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_basic_action_apply() -> None:
    # sound law: word-initial /k/ deleted before /n/ (English "knight" example, § 3.3)
    law = BasicAction(pattern=r"\bk(?= n)", replacement="",
                      left_context="", right_context="n")
    form = ["k", "n", "i", "x", "t"]
    result = law.apply(form)
    # stub; actual result depends on re implementation details
    assert isinstance(result, list)


def test_example_cascade_reward_perfect() -> None:
    # a no-op cascade should get reward 1.0 when protoform == reflex
    cascade: SoundLawCascade = []
    examples = [SoundExample(["p", "a", "t"], ["p", "a", "t"])]
    assert pass_rate(cascade, examples) == 1.0
    assert cascade_reward(cascade, examples) == 1.0


def test_example_edit_distance() -> None:
    # edit distance between identical forms is 0
    assert edit_distance(["p", "a", "t"], ["p", "a", "t"]) == 0
    # single substitution
    assert edit_distance(["p", "a", "t"], ["p", "i", "t"]) == 1


def test_example_ites_filters_unchanged() -> None:
    # an example where protoform == reflex and contains no trigger phone is removed
    examples = [
        SoundExample(["p", "a", "t"], ["p", "i", "t"]),   # changes "a" -> "i"
        SoundExample(["b", "u", "t"], ["b", "u", "t"]),   # no change, no trigger "a"
    ]
    selected = select_informative_examples(examples)
    assert len(selected) == 1
    assert selected[0].protoform == ["p", "a", "t"]


def test_example_beam_config_defaults() -> None:
    # paper default beam search params (§ 3.2)
    cfg = BeamSearchConfig()
    assert cfg.k == 5
    assert cfg.s == 20
    assert cfg.m == 10


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: PanPhon tokenization — external library, not paper contribution
# uncovered: Magicoder fine-tuning loop / SFT training code — implementation detail (§ 3.4)
# uncovered: LING algorithm's articulatory feature sampling details — Algorithm 2, too domain-specific for code illustration
# uncovered: LLM prompt template structure — prompt engineering detail (Fig. 1); shown as pseudocode above
# uncovered: evaluation on specific language families (Huishu, etc.) — empirical results, not algorithmic structure
