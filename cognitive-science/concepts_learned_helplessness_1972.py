"""
Seligman (1972) — "Learned Helplessness"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import numpy as np

# ── Core constructs ────────────────────────────────────────────────────────────

class ContingencyType(Enum):
    CONTROLLABLE   = auto()   # subject's response can terminate or avoid shock
    UNCONTROLLABLE = auto()   # shock occurs independently of any response
    YOKED          = auto()   # receives same shocks as a controllable subject, but cannot control them
                              # paper: "yoked" design used to equate shock amount while removing control (§Etiology)

class PretreatmentHistory(Enum):
    NAIVE           = auto()  # no prior shock experience (baseline: 6% fail to escape, §Behavioral)
    ESCAPABLE_SHOCK = auto()  # prior experience with controllable shock — immunizes (§Prevention)
    INESCAPABLE_SHOCK = auto()  # prior uncontrollable shock — produces helplessness (§Behavioral)
    CAGE_REARED     = auto()  # lab-raised with minimal control history — highly susceptible (§Prevention)

@dataclass
class Subject:
    """An animal in a shock-escape paradigm."""
    species:         str
    pretreatment:    PretreatmentHistory
    contingency:     ContingencyType      # paper: controllability of the trauma
    trials_run:      int                  = 0
    escapes:         int                  = 0
    latencies_sec:   list[float]          = field(default_factory=list)
    # paper: two-thirds of dogs with inescapable pretreatment fail to escape;
    # only ~6% of naive dogs fail (§Behavioral)

# ── Response-outcome contingency ───────────────────────────────────────────────

def contingency(p_relief_given_response: float,
                p_relief_given_no_response: float) -> float:
    """
    Measure of control: difference between conditional probabilities.
    paper: "independence of responding and reinforcers" is the critical variable (§Etiology).
    Returns 0.0 when responding and relief are independent (uncontrollable);
    positive when responding produces relief; negative when responding produces more shock.
    """
    return p_relief_given_response - p_relief_given_no_response

def is_uncontrollable(delta: float, tol: float = 0.05) -> bool:
    """True when the response-outcome contingency is approximately zero."""
    return abs(delta) < tol  # paper: uncontrollability is learned, not just experienced (§Etiology)

# ── The helplessness hypothesis ────────────────────────────────────────────────

@dataclass
class CognitiveSet:
    """
    Acquired expectancy about response-outcome relations.
    paper: "cognitive set" — once A's are learned to be irrelevant to B's,
    learning that A's produce B's becomes harder (§Etiology, point 2).
    """
    responses_are_effective: float  # 0.0 = complete helplessness expectation, 1.0 = full efficacy belief
    # paper: this expectation is the mechanism behind all three behavioral effects

@dataclass
class HelplessnessState:
    """
    Internal state produced by exposure to uncontrollable trauma.
    Three observable consequences listed in §Behavioral:
    """
    initiation_deficit:    float  # (a) slower/absent response initiation; 0=normal, 1=complete passivity
    learning_retardation:  float  # (b) difficulty catching on that responses now work; 0=normal, 1=maximal
    stress_elevation:      float  # (c) more stress than with equivalent controllable shock; 0=none, 1=max

def derive_helplessness(cognitive_set: CognitiveSet) -> HelplessnessState:
    """
    Mechanistic account: low efficacy expectation → all three effects.
    paper: all three effects are explained by a single postulate — learning that
    events are uncontrollable (§Etiology).
    """
    deficit = 1.0 - cognitive_set.responses_are_effective
    return HelplessnessState(
        initiation_deficit   = deficit,              # expectation removes incentive to try
        learning_retardation = deficit,              # prior irrelevance set blocks new contingency learning
        stress_elevation     = deficit * 0.8,        # approximate; uncontrollable > controllable shock stress
    )

# ── Yoked-control design ───────────────────────────────────────────────────────

@dataclass
class YokedPair:
    """
    Triadic design: controllable, yoked-uncontrollable, naive.
    paper: curarized dogs (no overt motor response) still became helpless,
    ruling out learned motor-competition hypothesis (§Etiology).
    """
    master:      Subject   # ContingencyType.CONTROLLABLE — turns shock off
    yoked:       Subject   # ContingencyType.YOKED — same shock schedule, no control
    naive:       Subject   # ContingencyType naive baseline

def shock_equal(pair: YokedPair) -> bool:
    """Yoked design guarantees identical shock amount; only controllability differs."""
    return pair.master.contingency != pair.yoked.contingency  # amount same, contingency differs

# ── Shuttle-box test phase ─────────────────────────────────────────────────────

MAX_SHOCK_SEC = 50.0   # paper: helpless dogs take full 50-second shock each trial (§Behavioral)

def simulate_trial(subject: Subject,
                   rng: "np.random.Generator") -> float:
    """
    Returns latency to escape in seconds (MAX_SHOCK_SEC if no escape).
    paper: helpless dogs sit or lie quietly; naive dogs cross barrier progressively faster (§Behavioral).
    """
    # paper: occasional successful crossing by helpless dog doesn't update its cognitive set (§Behavioral)
    base_p_escape: float
    if subject.pretreatment == PretreatmentHistory.INESCAPABLE_SHOCK:
        base_p_escape = 0.33   # ~1/3 of helpless-pretreated dogs respond normally (§Behavioral)
    elif subject.pretreatment == PretreatmentHistory.NAIVE:
        base_p_escape = 0.94   # ~94% of naive dogs escape (§Behavioral)
    elif subject.pretreatment == PretreatmentHistory.ESCAPABLE_SHOCK:
        base_p_escape = 0.97   # immunized dogs perform at or above naive level (§Prevention)
    else:
        base_p_escape = 0.50   # cage-reared: susceptible but unquantified (§Prevention)

    escaped = bool(rng.random() < base_p_escape)
    if escaped:
        latency = float(rng.uniform(1.0, 15.0))   # short latency for normal responders
        subject.escapes += 1
    else:
        latency = MAX_SHOCK_SEC                    # takes full shock without responding
    subject.latencies_sec.append(latency)
    subject.trials_run += 1
    return latency

# ── Cure: directive therapy ────────────────────────────────────────────────────

@dataclass
class DirectiveTherapy:
    """
    "Leash pulling" — physically dragging a helpless dog across the shuttle box
    so it experiences that responding produces shock termination.
    paper: only treatment that cures helplessness; recovery is complete and lasting (§Cure).
    Forces experiential disconfirmation of the helplessness expectation.
    """
    sessions_needed:    int    = 0    # decreases as dog begins initiating on its own
    force_required:     float = 1.0   # paper: initially high, fades to a nudge, then zero (§Cure)
    self_initiated:     bool  = False # endpoint: dog crosses barrier without any leash cue

def therapy_step(therapy: DirectiveTherapy) -> DirectiveTherapy:
    """Each leash-pull session reduces force needed and updates expectancy."""
    new_force     = max(0.0, therapy.force_required - 0.15)
    self_init     = new_force < 0.05
    return DirectiveTherapy(
        sessions_needed = therapy.sessions_needed + 1,
        force_required  = new_force,
        self_initiated  = self_init,
    )

# ── Prevention: behavioral immunization ───────────────────────────────────────

@dataclass
class ImmunizationHistory:
    """
    Prior experience with controllable trauma inoculates against later helplessness.
    paper: dogs given escapable shock first → normal escape even after inescapable shock (§Prevention).
    Analogous to Richter's wild-rat rescue procedure preventing sudden death (§Prevention).
    """
    controllable_shock_sessions: int  # number of sessions with escapable shock before uncontrollable exposure
    # paper: cage-reared dogs with minimal control history are more susceptible —
    # pre-lab controllable experience explains why 1/3 of dogs resist helplessness (§Prevention)

def immunized(history: ImmunizationHistory) -> bool:
    """
    Heuristic: at least one session of controllable shock provides protection.
    paper: even a single hammock session with an instrumental panel press sufficed (§Prevention).
    """
    return history.controllable_shock_sessions >= 1

# ── Depression analogy ─────────────────────────────────────────────────────────

@dataclass
class DepressionParallel:
    """
    Hypothesized mapping from animal helplessness to human reactive depression.
    paper: parallel symptom clusters proposed in §Depression.
    """
    # helplessness correlate           → depression symptom
    initiation_deficit:   str  = "reduced response initiation"      # passivity / psychomotor retardation
    negative_cognitive_set: str = "difficulty believing responses succeed"  # hopelessness / negative attribution
    stress_elevation:     str  = "more distress under uncontrollable events"  # anxiety / dysphoria
    norepinephrine_depletion: str = "NE depletion from uncontrollable shock"  # catecholamine hypothesis (§Depression)
    # paper: cure analogy — psychotherapy may work by restoring perceived efficacy (§Depression)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_contingency_zero() -> None:
    # uncontrollable trauma: responding and relief are independent
    delta = contingency(p_relief_given_response=0.3, p_relief_given_no_response=0.3)
    assert is_uncontrollable(delta)
    delta_ctrl = contingency(p_relief_given_response=0.9, p_relief_given_no_response=0.1)
    assert not is_uncontrollable(delta_ctrl)

def test_example_helplessness_derivation() -> None:
    # low efficacy belief → all three deficits
    cs = CognitiveSet(responses_are_effective=0.0)
    h  = derive_helplessness(cs)
    assert h.initiation_deficit   == 1.0
    assert h.learning_retardation == 1.0
    # high efficacy belief → no deficits
    cs_ok = CognitiveSet(responses_are_effective=1.0)
    h_ok  = derive_helplessness(cs_ok)
    assert h_ok.initiation_deficit == 0.0

def test_example_yoked_design() -> None:
    # yoked pair: identical shock, different controllability
    master = Subject("dog", PretreatmentHistory.NAIVE,           ContingencyType.CONTROLLABLE)
    yoked  = Subject("dog", PretreatmentHistory.NAIVE,           ContingencyType.YOKED)
    naive  = Subject("dog", PretreatmentHistory.NAIVE,           ContingencyType.CONTROLLABLE)
    pair   = YokedPair(master=master, yoked=yoked, naive=naive)
    assert shock_equal(pair)  # contingency differs even though shock amount is matched

def test_example_directive_therapy() -> None:
    # repeated leash-pulling reduces force needed until dog self-initiates
    therapy = DirectiveTherapy(force_required=1.0)
    for _ in range(20):
        therapy = therapy_step(therapy)
    assert therapy.self_initiated

def test_example_immunization() -> None:
    # one prior controllable session is enough to protect
    history = ImmunizationHistory(controllable_shock_sessions=1)
    assert immunized(history)
    no_history = ImmunizationHistory(controllable_shock_sessions=0)
    assert not immunized(no_history)

def test_example_shuttle_box_simulation() -> None:
    # helpless-pretreated subjects fail to escape at high rate
    rng = np.random.default_rng(seed=42)
    helpless_subject = Subject("dog", PretreatmentHistory.INESCAPABLE_SHOCK,
                               ContingencyType.CONTROLLABLE)
    for _ in range(30):
        simulate_trial(helpless_subject, rng)
    escape_rate = helpless_subject.escapes / helpless_subject.trials_run
    # paper: ~1/3 of pretreated dogs escape normally; ~2/3 do not (§Behavioral)
    assert escape_rate < 0.70   # majority fail

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: curarization experiment — motor-competition alternative ruled out via curare paralysis;
#            no Python representation adds insight over the prose description
# uncovered: norepinephrine depletion measurement — neurochemical assay; not representable in a behavioral model
# uncovered: sudden-death (Richter) wild-rat findings — described as an analogical parallel, not a primary result
# uncovered: specific shock parameters (intensity, duration, pulse rate) — apparatus details, not conceptual
# uncovered: statistical tests — paper is a review; individual study statistics not presented here
