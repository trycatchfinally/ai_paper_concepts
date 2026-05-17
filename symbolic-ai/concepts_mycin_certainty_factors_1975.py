"""
Shortliffe & Buchanan (1975) — "A Model of Inexact Reasoning in Medicine"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

# ── §5 Belief measures ────────────────────────────────────────────────────────
# The paper introduces three numerical measures to replace raw conditional
# probability for judgmental knowledge.  All three are defined over the
# interval [-1, +1] (CF) or [0, 1] (MB, MD).

def measure_of_belief(p_h: float, p_h_given_e: float) -> float:
    """MB[h, e] — proportionate decrease in *Disbelief* caused by evidence e.

    Paper definition (§5):
        MB[h, e] = (max(P(h|e), P(h)) - P(h)) / (1 - P(h))
                 = 0  if P(h) = 1  (already certain; no disbelief to reduce)
    """
    if p_h == 1.0:
        return 0.0
    # MB is only positive when e confirms h (P(h|e) > P(h)); otherwise 0
    numerator = max(p_h_given_e, p_h) - p_h
    return numerator / (1.0 - p_h)

def measure_of_disbelief(p_h: float, p_h_given_e: float) -> float:
    """MD[h, e] — proportionate decrease in *Belief* caused by evidence e.

    Paper definition (§5):
        MD[h, e] = (P(h) - min(P(h|e), P(h))) / P(h)
                 = 0  if P(h) = 0  (already impossible; no belief to reduce)
    """
    if p_h == 0.0:
        return 0.0
    # MD is only positive when e disconfirms h (P(h|e) < P(h)); otherwise 0
    numerator = p_h - min(p_h_given_e, p_h)
    return numerator / p_h

def certainty_factor(mb: float, md: float) -> float:
    """CF[h, e] = MB[h, e] - MD[h, e]   (§5, equation after MD definition).

    CF combines both measures into a signed scalar:
      CF > 0  →  net confirmation of h
      CF < 0  →  net disconfirmation of h
      CF = 0  →  evidence is independent of h (or evidence is balanced)

    Note: MB and MD are mutually exclusive — when one is positive the other
    is 0 by construction — so CF = MB when confirming, CF = -MD when
    disconfirming.  Both becoming non-zero is possible only when multiple
    pieces of evidence are combined (§6).
    """
    return mb - md

# ── §5 Key property: Paradox 1 resolution ─────────────────────────────────────
# Experts felt that evidence supporting h to degree X does *not* support
# not-h to degree 1-X (unlike probability).  The paper shows CF[h,e] + CF[not_h,e] = 0,
# meaning confirming h disconfirms not-h by an equal CF, not by 1-CF.  §5 proof:
#   CF[not_h, e] = MB[not_h, e] - MD[not_h, e]
#                = (P(h) - P(h|e)) / (1-P(h))  when e disconfirms not-h
#   since MB[h, e] = MD[not_h, e], the sum is 0, not 1.

def cf_of_negation(p_h: float, p_h_given_e: float) -> float:
    """CF[not_h, e] — certainty factor for the negation of a hypothesis."""
    p_not_h        = 1.0 - p_h
    p_not_h_given_e = 1.0 - p_h_given_e
    mb_neg = measure_of_belief(p_not_h, p_not_h_given_e)
    md_neg = measure_of_disbelief(p_not_h, p_not_h_given_e)
    return certainty_factor(mb_neg, md_neg)

# ── §3 Rule structure ─────────────────────────────────────────────────────────
# MYCIN rules follow an IF-THEN shape.  The premise is a conjunction (and
# optionally disjunction) of clinical observations; the action is a hypothesis
# with an associated CF supplied by the domain expert on a 1–10 scale divided
# by 10 (footnote 5).

@dataclass
class Condition:
    attribute: str   # e.g. "stain", "morphology", "aerobicity"
    value:     str   # e.g. "gram-positive", "coccus", "aerobic"

@dataclass
class Rule:
    """A single MYCIN decision rule (§3 example rule).

    Paper example:
      IF   stain=gram-positive AND morphology=coccus AND growth=chains
      THEN identity=streptococcus  CF=0.7
    """
    premise:    list[Condition]      # paper: premise — conjunction of conditions
    hypothesis: str                  # paper: action — the conclusion being supported
    cf_expert:  float                # paper: certainty factor assigned by the expert (§7)

# ── §6 Combining function 1: incrementally acquired evidence ──────────────────
# When evidence arrives piece by piece, MB and MD are updated using a recursive
# formula that applies each new piece proportionately to the remaining
# Disbelief (for MB) or Belief (for MD).  The formula parallels the sequential
# Bayes update but substitutes MB/MD for probabilities (footnote 13).

def combine_mb(mb_prior: float, mb_new: float) -> float:
    """Combine two MB values when a new piece of confirming evidence arrives.

    Combining function 1a (§6):
        MB[h, S1 & S2] = MB[h, S1] + MB[h, S2] * (1 - MB[h, S1])
                       = 1  if MD[h, S1 & S2] = 1  (absolute disconfirmation overrides)

    The recursion ensures MB asymptotically approaches 1 but never reaches it
    unless evidence logically implies h with certainty (criterion 1a, §6).
    """
    return mb_prior + mb_new * (1.0 - mb_prior)

def combine_md(md_prior: float, md_new: float) -> float:
    """Combine two MD values when a new piece of disconfirming evidence arrives.

    Combining function 1b (§6):
        MD[h, S1 & S2] = MD[h, S1] + MD[h, S2] * (1 - MD[h, S1])
    """
    return md_prior + md_new * (1.0 - md_prior)

# ── §6 Combining function 4: uncertain evidence (evidence as hypothesis) ──────
# If the truth of a premise condition S is itself uncertain (CF[S, E] known
# from prior inference), the expert's rule CF is scaled down proportionally.

def scale_by_evidence_certainty(cf_expert: float, cf_evidence: float) -> float:
    """Adjust a rule's CF when its premise is not known with certainty.

    Combining function 4 (§6):
        MB[h, S] = MB'[h, S] * max(0, CF[S, E])
        MD[h, S] = MD'[h, S] * max(0, CF[S, E])

    Here cf_expert encodes MB' or MD' (from the expert-supplied rule), and
    cf_evidence is the certainty factor of the premise given current evidence.
    Negative CF[S, E] means the premise is disconfirmed; max(0, …) zeroes it out.
    """
    return cf_expert * max(0.0, cf_evidence)

# ── §6 Combining functions 2 & 3: conjunctions and disjunctions ───────────────
# Used to evaluate complex premises involving AND/OR of conditions.

def mb_conjunction(mb1: float, mb2: float) -> float:
    """MB[h1 AND h2, E] = min(MB[h1, E], MB[h2, E])   (function 2a, §6)."""
    return min(mb1, mb2)

def md_conjunction(md1: float, md2: float) -> float:
    """MD[h1 AND h2, E] = max(MD[h1, E], MD[h2, E])   (function 2b, §6)."""
    return max(md1, md2)

def mb_disjunction(mb1: float, mb2: float) -> float:
    """MB[h1 OR h2, E] = max(MB[h1, E], MB[h2, E])    (function 3a, §6)."""
    return max(mb1, mb2)

def md_disjunction(md1: float, md2: float) -> float:
    """MD[h1 OR h2, E] = min(MD[h1, E], MD[h2, E])    (function 3b, §6)."""
    return min(md1, md2)

# ── §7 Hypothesis belief state ────────────────────────────────────────────────
# MYCIN tracks, for each hypothesis, the accumulated MB and MD as rules fire.
# Both start at 0 (no evidence).  CF is derived on demand.

@dataclass
class HypothesisState:
    """Running belief state for a single diagnostic hypothesis (§7)."""
    identity: str             # e.g. "streptococcus"
    mb:       float = 0.0    # paper: measure of Belief accumulated so far
    md:       float = 0.0    # paper: measure of Disbelief accumulated so far

    @property
    def cf(self) -> float:
        """CF = MB - MD; used for ranking competing hypotheses (§7)."""
        return self.mb - self.md

    def update_from_rule(self, rule_cf: float) -> None:
        """Apply one fired rule to the running MB or MD (§7 walkthrough).

        If rule_cf > 0, the rule is confirming → update MB via function 1.
        If rule_cf < 0, the rule is disconfirming → update MD via function 1.
        If rule_cf = 0, the rule has no effect.
        """
        if rule_cf > 0.0:
            self.mb = combine_mb(self.mb, rule_cf)
        elif rule_cf < 0.0:
            self.md = combine_md(self.md, abs(rule_cf))

# ── §7 Therapy selection via CF ranking ───────────────────────────────────────
# MYCIN does not just pick the top hypothesis.  It ranks all confirmed
# hypotheses by CF and selects the smallest prefix whose CF sum exceeds a
# threshold z = 0.9 * total_confirmed_cf.  This covers residual uncertainty.

def select_therapy_targets(
    states: list[HypothesisState],
    threshold_fraction: float = 0.9,
) -> list[HypothesisState]:
    """Return the hypotheses that therapy must cover (§7 selection rule).

    Rank confirmed hypotheses (CF > 0) highest-first.  Accumulate until the
    running sum exceeds z, where z = threshold_fraction * sum(all confirmed CFs).
    """
    confirmed = sorted(
        [s for s in states if s.cf > 0.0],
        key=lambda s: s.cf,
        reverse=True,
    )
    total_cf = sum(s.cf for s in confirmed)
    z        = threshold_fraction * total_cf
    running  = 0.0
    selected: list[HypothesisState] = []
    for s in confirmed:
        selected.append(s)
        running += s.cf
        if running >= z:
            break
    return selected

# ── §5 Appendix: upper bound on sum of CFs for mutually exclusive hypotheses ──
# Proved in the appendix: if k mutually exclusive hypotheses are ALL confirmed
# by evidence e, their CF sum < 1 (equals 1 only when k=1 and e implies h
# with certainty).  This allows consistency-checking of expert-supplied rules.

def cf_sum_valid(cfs: list[float]) -> bool:
    """Check that expert-supplied CFs for mutually exclusive confirmed hypotheses
    satisfy the paper's upper-bound constraint (§5 appendix).

    Returns True if sum <= 1.0 (within floating-point tolerance).
    """
    confirmed_sum = sum(cf for cf in cfs if cf > 0.0)
    return confirmed_sum <= 1.0 + 1e-9

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mb_md_cf_basic() -> None:
    # §5 definitions: when P(h)=0.01 and P(h|e)=0.7, MB dominates
    mb = measure_of_belief(p_h=0.01, p_h_given_e=0.7)
    md = measure_of_disbelief(p_h=0.01, p_h_given_e=0.7)
    cf = certainty_factor(mb, md)
    assert md == 0.0           # confirming evidence → MD stays 0
    assert 0.0 < mb <= 1.0
    assert cf == mb

def test_example_paradox_1_resolution() -> None:
    # §5: CF[h,e] + CF[not_h, e] should equal 0, not 1
    p_h        = 0.1
    p_h_given_e = 0.7
    mb = measure_of_belief(p_h, p_h_given_e)
    md = measure_of_disbelief(p_h, p_h_given_e)
    cf_h     = certainty_factor(mb, md)
    cf_not_h = cf_of_negation(p_h, p_h_given_e)
    assert abs(cf_h + cf_not_h) < 1e-9   # sum is 0, not 1

def test_example_streptococcus_rule() -> None:
    # §3 / §7: gram-positive coccus in chains → streptococcus, CF=0.7
    rule = Rule(
        premise=[
            Condition("stain",    "gram-positive"),
            Condition("morphology", "coccus"),
            Condition("growth",   "chains"),
        ],
        hypothesis="streptococcus",
        cf_expert=0.7,
    )
    assert rule.cf_expert == 0.7

def test_example_sequential_evidence_accumulation() -> None:
    # §7 numeric walkthrough: H1 streptococcus updated by three rules
    h1 = HypothesisState("streptococcus")
    h1.update_from_rule(0.3)   # first rule CF=0.3 → MB=0.3, MD=0
    assert abs(h1.mb - 0.3) < 1e-9
    h1.update_from_rule(0.2)   # second rule CF=0.2 → MB = 0.3 + 0.2*(1-0.3) = 0.44
    assert abs(h1.mb - 0.44) < 1e-9
    h1.update_from_rule(-0.1)  # third rule CF=-0.1 → MD = 0.1
    assert abs(h1.md - 0.1) < 1e-9
    assert abs(h1.cf - 0.34) < 1e-9  # paper states final CF = 0.44 - 0.1 = 0.34

def test_example_uncertain_premise_scaling() -> None:
    # §7: premise S3=chains is not certain (CF[S3,E]=0.6); scale down rule
    cf_expert     = 0.7   # expert CF for the streptococcus rule
    cf_chains     = 0.6   # CF[chains given current evidence]
    cf_gram       = 1.0   # gram stain known with certainty
    cf_morphology = 1.0   # coccus known with certainty

    # CF[S1 & S2 & S3, E] via function 2 (conjunction) then 4 (scale)
    cf_premise_combined = mb_conjunction(
        mb_conjunction(cf_gram, cf_morphology), cf_chains
    )                                  # min(1, 1, 0.6) = 0.6
    cf_rule_scaled = scale_by_evidence_certainty(cf_expert, cf_premise_combined)
    assert abs(cf_rule_scaled - 0.42) < 1e-9   # paper: 0.7 * 0.6 = 0.42

def test_example_mutually_exclusive_cf_bound() -> None:
    # §5 appendix: sum of CFs for mutually exclusive confirmed hypotheses ≤ 1
    # Expert gives CF[streptococcus,e]=0.7 and CF[staphylococcus,e]=0.4 →
    # sum=1.1 > 1 → irrational; the paper says expert must revise.
    assert not cf_sum_valid([0.7, 0.4])  # violates the upper bound
    assert cf_sum_valid([0.6, 0.3])      # valid assignment

def test_example_therapy_selection() -> None:
    # §7: pick hypotheses that together cover 90% of total confirmed CF mass
    states = [
        HypothesisState("streptococcus",    mb=0.7),
        HypothesisState("staphylococcus",   mb=0.2),
        HypothesisState("enterobacteriaceae", mb=0.05),
    ]
    targets = select_therapy_targets(states, threshold_fraction=0.9)
    # streptococcus alone (0.7) covers 0.7/0.95 ≈ 73.7%; need staphylococcus too
    assert len(targets) == 2
    assert targets[0].identity == "streptococcus"

def test_example_conjunction_disjunction_premise() -> None:
    # §6 function 2&3: evaluating MB for a complex premise like S1 & S2 & (S3 | S4)
    mb_s1 = 1.0  # gram negative: certain
    mb_s2 = 1.0  # rod: certain
    mb_s3 = 0.4  # aerobic: partially confirmed
    mb_s4 = 0.5  # aerobicity unknown: partially confirmed
    # MB[S3 | S4] = max(0.4, 0.5) = 0.5  (function 3a)
    mb_disj   = mb_disjunction(mb_s3, mb_s4)
    # MB[S1 & S2 & (S3|S4)] = min(1.0, 1.0, 0.5) = 0.5  (function 2a)
    mb_premise = mb_conjunction(mb_conjunction(mb_s1, mb_s2), mb_disj)
    assert abs(mb_premise - 0.5) < 1e-9

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Bayes' theorem formulation (§2) — included only as motivation for
#   why CF is needed; code does not add insight beyond the formulas in the text.
# uncovered: Hempel's Paradox of the Ravens (§4) — a philosophical argument,
#   not an algorithm; no code representation is meaningful.
# uncovered: fuzzy sets / surprise / choice alternative frameworks (§4) —
#   mentioned as foils; not part of the MYCIN model.
# uncovered: CF approximation quality study (§6, Figure 1) — simulation
#   comparing CF vs CF* over hundreds of patients; the code model is correct
#   but the empirical validation graph cannot be reproduced without the data.
# uncovered: mathematical proof of upper bound (Appendix) — purely algebraic;
#   cf_sum_valid() captures the conclusion; code adds nothing to the proof steps.
# uncovered: backward-chaining rule invocation order (§7) — the search strategy
#   is described qualitatively; the full interpreter requires significant
#   implementation not central to the paper's contribution.
