"""
Maier & Seligman (1976) — "Learned Helplessness: Theory and Evidence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Contingency space (§ "Uncontrollability and the Instrumental Training Space") ──

@dataclass
class Contingency:
    """Two-dimensional response–outcome contingency space (Figure 1).

    Learning theorists historically represented instrumental contingencies as a
    single probability p(RF/R). Maier & Seligman argue that a second dimension
    is required: p(RF/R̄) — the probability of an outcome in the absence of a
    response.  Organisms are sensitive to BOTH dimensions conjointly.
    """
    p_rf_given_r:      float  # p(RF/R)  — outcome prob. when response IS made
    p_rf_given_no_r:   float  # p(RF/R̄) — outcome prob. when response is NOT made

    def is_controllable(self) -> bool:
        """Control exists iff p(RF/R) ≠ p(RF/R̄). (Equation 1 in paper.)"""
        return self.p_rf_given_r != self.p_rf_given_no_r

    def is_independent(self) -> bool:
        """Response–outcome independence: p(RF/R) = p(RF/R̄). (Equation 2.)
        Points on the 45° diagonal of Figure 1 satisfy this condition.
        """
        return self.p_rf_given_r == self.p_rf_given_no_r


# Representative points from Figure 1
CONTINUOUS_REINFORCEMENT = Contingency(1.0, 0.0)   # point a — full control
DRO_SCHEDULE             = Contingency(0.0, 1.0)   # point b — reinforced for NOT responding
PARTIAL_REINFORCEMENT    = Contingency(0.5, 0.2)   # point c — partial, but still controllable
UNCONTROLLABLE_50PCT     = Contingency(0.5, 0.5)   # on 45° diagonal — uncontrollable


# ── Triadic design (§ "Triadic Design") ──────────────────────────────────────

class PretreatmentGroup(Enum):
    ESCAPE      = auto()  # can terminate shock/noise by responding   — "executive"
    YOKED       = auto()  # identical physical outcome, no response control — "helpless"
    NAIVE       = auto()  # no pretreatment; no outcome at all


@dataclass
class TriadicDesign:
    """The canonical within-subjects control that isolates uncontrollability from
    mere exposure to an aversive event.

    Seligman & Maier (1967): dogs in the YOKED group received identical shocks to
    the ESCAPE group (same number, duration, pattern) but failed to escape in a
    later shuttle box; ESCAPE and NAIVE groups did not fail.  This rules out
    adaptation, sensitization, and trauma-per-se accounts.
    """
    escape_group: list[str] = field(default_factory=list)  # controllable pretreatment
    yoked_group:  list[str] = field(default_factory=list)  # uncontrollable, matched shock
    naive_group:  list[str] = field(default_factory=list)  # no pretreatment

    def confound_is_controlled(self) -> bool:
        """Physical stimulation is equated between ESCAPE and YOKED; only
        controllability differs — so any difference in test performance is
        attributable to controllability alone.
        """
        # In real experiments: shock params are identical by yoke coupling
        return True


# ── Three deficit categories (§ "Effects of Uncontrollability") ──────────────

class HelplessnessDeficit(Enum):
    MOTIVATIONAL = auto()   # failure to initiate voluntary responses to trauma
    COGNITIVE    = auto()   # failure to learn that responding was successful
    EMOTIONAL    = auto()   # depression / anxiety; greater than after controllable events


@dataclass
class OrganismState:
    """Post-uncontrollability state of a subject.

    All three deficit types are attributed to the same underlying mechanism:
    the expectation that response and outcome are independent.
    """
    expectation_independent: bool        # the organism learned R–RF independence
    motivational_deficit:    bool        # waning incentive to respond (§ Motivational)
    cognitive_set:           bool        # difficulty perceiving that R worked (§ Cognitive)
    emotional_disruption:    bool        # heightened fear → depression if uncontrollable

    @classmethod
    def after_inescapable_shock(cls) -> OrganismState:
        return cls(
            expectation_independent=True,
            motivational_deficit=True,
            cognitive_set=True,
            emotional_disruption=True,
        )

    @classmethod
    def after_escapable_shock(cls) -> OrganismState:
        return cls(
            expectation_independent=False,
            motivational_deficit=False,
            cognitive_set=False,
            emotional_disruption=False,
        )


# ── Species and task generality (§ Motivational Deficits, various subsections) ─

HELPLESSNESS_DEMONSTRATED_IN: list[str] = [
    "dogs",      # Overmier & Seligman 1967; Seligman & Maier 1967 — canonical
    "cats",      # Thomas & Baiter (in press), hammock + cat shuttle box
    "fish",      # Padilla et al. 1970, goldfish aquatic shuttle box
    "rats",      # Maier et al. 1973; requires FR-2 or FR-3 response (harder contingency)
    "mice",      # Braud et al. 1969, pole-climbing → water escape
    "humans",    # Hiroto 1974; inescapable noise → hand-shuttle failure
]

# Rats are a special case: FR-1 shuttling often shows NO deficit because it
# is a high-probability species-specific defense response (Bolles 1970) that
# is elicited (not learned) by shock.  Helplessness appears when the test
# response is harder: FR-2, FR-3, or a delayed contingency (§ Rats).
class RatResponseRequirement(Enum):
    FR1  = 1   # single shuttle-box crossing — typically NO helplessness deficit in rats
    FR2  = 2   # two crossings required      — helplessness deficit observed
    FR3  = 3   # three crossings required    — strong deficit (Seligman & Beagley 1975)


# ── Cognitive set: the Miller & Seligman expectancy-change paradigm (§ Cognitive) ──

@dataclass
class ExpectancyTrial:
    outcome:   str    # "success" or "failure" — arranged by experimenter
    pre_rating: float  # subject's 0-10 confidence before this trial


@dataclass
class ExpectancyChangeData:
    """Measures whether a subject updates beliefs about personal control.

    Miller & Seligman (1975): after inescapable noise subjects showed near-zero
    expectancy change following outcomes on a SKILL task; escapable-noise and
    no-noise controls showed large changes.  On a CHANCE task all groups were
    equivalent — the deficit is specific to perceived causal relationship.
    """
    group:          PretreatmentGroup
    skill_changes:  list[float]   # expectancy delta after each skill-task outcome
    chance_changes: list[float]   # expectancy delta after each chance-task outcome

    def shows_cognitive_deficit(self) -> bool:
        """Helpless subjects treat skilled outcomes like chance outcomes."""
        if not self.skill_changes or not self.chance_changes:
            return False
        avg_skill  = sum(self.skill_changes)  / len(self.skill_changes)
        avg_chance = sum(self.chance_changes) / len(self.chance_changes)
        # Helpless: skill changes are as small as chance changes
        return self.group == PretreatmentGroup.YOKED and abs(avg_skill - avg_chance) < 0.5


# ── The three-step causal chain (§ "Learned Helplessness Theory") ────────────

class ContingencyInfo(NamedTuple):
    """Step 1: objective property of the world — information about R–RF relation."""
    p_rf_r:    float  # p(RF/R)
    p_rf_no_r: float  # p(RF/R̄)


class Expectation(NamedTuple):
    """Step 2: cognitive representation — the organism's internal model.

    This is the theoretically critical intermediate step.  The paper argues that
    the expectation, not the objective contingency, drives behavior.  Evidence:
    Glass & Singer (1972) show that merely TELLING subjects they have control
    (even when they do not act on it) produces normal performance.
    """
    believes_independent: bool   # "response won't change outcomes"
    confidence:           float  # strength of the expectation (0–1)


class BehavioralOutcome(NamedTuple):
    """Step 3: behavioral consequences of the expectation."""
    response_initiated:  bool   # motivational effect
    contingency_learned: bool   # cognitive effect — did the subject detect R→RF?
    emotional_state:     str    # "fear" | "depression" | "neutral"


def helplessness_chain(
    info: ContingencyInfo,
) -> tuple[Expectation, BehavioralOutcome]:
    """Information → Cognitive representation → Behavior (§ Theory, p. 18)."""
    independent = abs(info.p_rf_r - info.p_rf_no_r) < 0.01
    exp = Expectation(believes_independent=independent, confidence=0.9 if independent else 0.1)
    if exp.believes_independent:
        beh = BehavioralOutcome(
            response_initiated=False,
            contingency_learned=False,
            emotional_state="depression",
        )
    else:
        beh = BehavioralOutcome(
            response_initiated=True,
            contingency_learned=True,
            emotional_state="neutral",
        )
    return exp, beh


# ── Associative interference with later contingency learning (§ Theory) ───────

@dataclass
class AssociativeMemory:
    """The organism accumulates R–RF pairings from all past experience.

    After inescapable shock the organism has many spurious pairings
    (R emitted, shock happened to stop; R not emitted, shock also stopped).
    When shock is later actually contingent on R, this prior independence
    learning interferes — a 'proactive interference' account of the cognitive
    deficit.  One success is insufficient to update a strong independence
    expectation.
    """
    pairings_r_rf:       int  # count of (response, shock-off) co-occurrences
    pairings_r_no_rf:    int  # count of (response, shock-continues) co-occurrences
    pairings_no_r_rf:    int  # count of (no-response, shock-off) — spurious!

    def contingency_signal(self) -> float:
        """Rough signal: how much does R predict RF beyond base rate?
        Positive → R causes RF. Near zero → independence learned.
        """
        total_r    = self.pairings_r_rf + self.pairings_r_no_rf
        if total_r == 0:
            return 0.0
        p_rf_r    = self.pairings_r_rf / total_r
        total_no_r = self.pairings_no_r_rf  # simplified: only counting RF events
        # Spurious no-R RF pairings dilute the signal
        p_rf_no_r = self.pairings_no_r_rf / max(total_no_r + 1, 1)
        return p_rf_r - p_rf_no_r


# ── Immunization and therapy (§ "Ways to Eliminate and Prevent Helplessness") ──

@dataclass
class PreventionProtocol:
    """Prior experience with CONTROLLABLE shock proactively protects against
    later learned helplessness (Seligman & Maier 1967, Maier & Rhoades 1975).

    Crucially, immunization transfers across TASKS (wheel-turn escape → shuttle
    box): it is control experience, not specific response strength, that matters.
    This disconfirms competing-motor-response accounts that predict task-specific
    benefit only.
    """
    prior_controllable_experience: bool
    task_same_as_immunization:     bool  # whether test task matches immunization task

    def predicts_immunity(self) -> bool:
        # Helplessness hypothesis: immunity from control experience transfers across tasks
        return self.prior_controllable_experience  # task identity irrelevant

    def competing_motor_predicts_immunity(self) -> bool:
        # Incompatible-response accounts require same response to have been strengthened
        return self.prior_controllable_experience and self.task_same_as_immunization


@dataclass
class TherapyProtocol:
    """Forcible exposure to the response–reinforcement contingency eliminates
    chronic helplessness ('putting through', Seligman et al. 1968).

    Dogs that had been helpless across multiple shuttle-box sessions were
    physically dragged across the barrier by the experimenter; after 20–50
    forced crossings each dog began to respond on its own.  The recovery was
    complete and lasting.  Therapy works by installing the expectation that R
    does produce RF, overriding the prior independence expectation.
    """
    forced_contingency_exposures: int  # number of experimenter-guided correct responses
    THRESHOLD: int = 20               # approximate minimum for recovery in dogs

    def predicts_recovery(self) -> bool:
        return self.forced_contingency_exposures >= self.THRESHOLD


# ── Alternative hypothesis scorecard (§ "Alternative Explanations") ──────────

class AlternativeHypothesis(Enum):
    ADAPTATION               = auto()  # adapted to shock → less motivated
    SENSITIZATION            = auto()  # oversensitized → disorganized responding
    INCOMPATIBLE_MOTOR_RESP  = auto()  # learned freezing/stillness competes with escape
    NOREPINEPHRINE_DEPLETION = auto()  # Weiss et al. 1975 — neurochemical account


@dataclass
class EvidenceAgainstAlternative:
    """Key disconfirming results for each alternative explanation."""
    hypothesis: AlternativeHypothesis
    disconfirmations: list[str]


ALTERNATIVE_EVIDENCE: list[EvidenceAgainstAlternative] = [
    EvidenceAgainstAlternative(
        hypothesis=AlternativeHypothesis.ADAPTATION,
        disconfirmations=[
            "Raising shuttle-box shock intensity does not eliminate deficit (Overmier & Seligman 1967)",
            "Escapable shock in same apparatus does not produce deficit; identical shocks, no adaptation",
            "Dogs vocalize and jerk to first shuttle-box shock — not adapted",
            "Immunization with escapable shock prevents helplessness; doesn't affect adaptation",
        ],
    ),
    EvidenceAgainstAlternative(
        hypothesis=AlternativeHypothesis.SENSITIZATION,
        disconfirmations=[
            "Reducing shuttle-box shock does not restore responding",
            "Same arguments as adaptation (points 5–7 in paper)",
            "Sensitization predicts inefficiency, not ABSENCE of responding",
        ],
    ),
    EvidenceAgainstAlternative(
        hypothesis=AlternativeHypothesis.INCOMPATIBLE_MOTOR_RESP,
        disconfirmations=[
            "Maier & Rhoades: wheel-turn escape immunizes against later inescapable shock "
            "in shuttle box — different response, so motor-response strengthening cannot explain",
            "Maier 1970 (DRO): training dogs to hold still (incompatible with shuttling) "
            "produced slow but eventual learning; inescapably shocked dogs never learned",
            "Curarized (paralyzed) dogs still showed helplessness — no movement to be punished "
            "(Overmier & Seligman 1967)",
            "Humans exposed to unsolvable problems (no shock) show helplessness — no motor response",
            "Maier & Testa 1975: 1-sec shock interruption restores FR-2 learning — only "
            "contingency clarity changed, not effort or shock duration",
        ],
    ),
    EvidenceAgainstAlternative(
        hypothesis=AlternativeHypothesis.NOREPINEPHRINE_DEPLETION,
        disconfirmations=[
            "Weiss et al. NE account not yet fully tested at publication time; "
            "paper treats it as open but notes it cannot explain human/cognitive effects",
        ],
    ),
]


# ── Cross-domain and appetitive generalization (§ Generality, § Appetitive) ───

GENERALIZATION_FINDINGS: list[str] = [
    "Shuttle box → water escape (Braud et al. 1969, mice): helplessness crosses modality",
    "Inescapable shock → frustration escape failure (Rosellini & Seligman 1975, rats)",
    "Inescapable shock → reduced shock-elicited aggression (Maier et al. 1972, rats)",
    "Inescapable noise → anagram solving failure (Hiroto & Seligman 1975, humans): "
    "transfers from aversive to cognitive domain",
    "Unsolvable discrimination problems → noise escape failure (Hiroto & Seligman 1975): "
    "controllability concept generalizes beyond shock",
    "Noncontingent food → slower acquisition of food-producing response (Engberg et al. 1973, pigeons): "
    "appetitive analogue to helplessness",
]


# ── Locus of control moderator (§ Man, Hiroto 1974) ──────────────────────────

class LocusOfControl(Enum):
    INTERNAL = auto()  # believes own responses shape outcomes (Rotter 1966)
    EXTERNAL = auto()  # believes outcomes occur by chance, beyond personal control


@dataclass
class HirotoDesign:
    """Hiroto (1974) — triadic noise study in college students.

    Two additional factors were crossed with escape/yoke/naive:
    1. Task framing (skill vs. chance instructions)
    2. Individual differences in locus of control (Rotter scale)

    All three factors independently produced helplessness-like responding,
    and their effects were additive — supporting a common expectation mechanism.
    """
    pretreatment:      PretreatmentGroup
    task_framing:      str              # "skill" | "chance"
    locus_of_control:  LocusOfControl

    def expected_helplessness(self) -> bool:
        """Any one of the three factors erodes the expectation that R produces RF."""
        yoked    = self.pretreatment == PretreatmentGroup.YOKED
        chance   = self.task_framing == "chance"
        external = self.locus_of_control == LocusOfControl.EXTERNAL
        return yoked or chance or external


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_contingency_space() -> None:
    # Uncontrollable outcome sits on the 45° diagonal; controllable does not
    assert UNCONTROLLABLE_50PCT.is_independent()
    assert not CONTINUOUS_REINFORCEMENT.is_independent()
    assert CONTINUOUS_REINFORCEMENT.is_controllable()
    assert not UNCONTROLLABLE_50PCT.is_controllable()


def test_example_triadic_design_isolates_controllability() -> None:
    # Physical shock is equated between escape and yoked; only controllability differs
    design = TriadicDesign(
        escape_group=["dog_A"],
        yoked_group=["dog_B"],
        naive_group=["dog_C"],
    )
    assert design.confound_is_controlled()


def test_example_three_step_chain() -> None:
    # Uncontrollable environment → independence expectation → behavioral deficits
    info = ContingencyInfo(p_rf_r=0.4, p_rf_no_r=0.4)   # perfectly independent
    exp, beh = helplessness_chain(info)
    assert exp.believes_independent
    assert not beh.response_initiated
    assert not beh.contingency_learned
    assert beh.emotional_state == "depression"


def test_example_controllable_no_helplessness() -> None:
    info = ContingencyInfo(p_rf_r=1.0, p_rf_no_r=0.0)
    exp, beh = helplessness_chain(info)
    assert not exp.believes_independent
    assert beh.response_initiated
    assert beh.contingency_learned


def test_example_associative_interference() -> None:
    # After inescapable shock: many spurious (no-R, RF) pairings dilute the signal
    helpless_memory = AssociativeMemory(
        pairings_r_rf=5,
        pairings_r_no_rf=20,   # responded but shock continued
        pairings_no_r_rf=18,   # shock stopped without any response — spurious
    )
    normal_memory = AssociativeMemory(
        pairings_r_rf=25,
        pairings_r_no_rf=5,
        pairings_no_r_rf=2,
    )
    assert helpless_memory.contingency_signal() < normal_memory.contingency_signal()


def test_example_immunization_cross_task() -> None:
    # Helplessness hypothesis: prior CONTROL (any task) provides immunity
    # Competing-motor hypothesis: only same-task strengthening helps
    same_task   = PreventionProtocol(prior_controllable_experience=True,  task_same_as_immunization=True)
    cross_task  = PreventionProtocol(prior_controllable_experience=True,  task_same_as_immunization=False)

    assert same_task.predicts_immunity()
    assert cross_task.predicts_immunity()           # helplessness hypothesis: yes
    assert same_task.competing_motor_predicts_immunity()
    assert not cross_task.competing_motor_predicts_immunity()   # competing-motor: no
    # Maier & Rhoades data support helplessness hypothesis (cross-task immunization works)


def test_example_rat_fr_requirement() -> None:
    # FR-1 often shows no deficit in rats; FR-2 and FR-3 reliably do
    assert RatResponseRequirement.FR1.value == 1
    assert RatResponseRequirement.FR2.value == 2
    assert RatResponseRequirement.FR3.value == 3


def test_example_cognitive_deficit_skill_vs_chance() -> None:
    helpless = ExpectancyChangeData(
        group=PretreatmentGroup.YOKED,
        skill_changes=[0.1, -0.1, 0.2, 0.0],    # near-zero: treats skill like chance
        chance_changes=[0.1, 0.0, -0.1, 0.1],
    )
    normal = ExpectancyChangeData(
        group=PretreatmentGroup.NAIVE,
        skill_changes=[1.5, -1.2, 1.8, -0.9],   # large updates: perceives control
        chance_changes=[0.1, 0.0, -0.1, 0.1],
    )
    assert helpless.shows_cognitive_deficit()
    assert not normal.shows_cognitive_deficit()


def test_example_hiroto_three_factors() -> None:
    # Any one of: yoked pretreatment, chance framing, external locus → helplessness
    case_a = HirotoDesign(PretreatmentGroup.YOKED,  "skill",  LocusOfControl.INTERNAL)
    case_b = HirotoDesign(PretreatmentGroup.NAIVE,  "chance", LocusOfControl.INTERNAL)
    case_c = HirotoDesign(PretreatmentGroup.NAIVE,  "skill",  LocusOfControl.EXTERNAL)
    case_d = HirotoDesign(PretreatmentGroup.ESCAPE, "skill",  LocusOfControl.INTERNAL)
    assert case_a.expected_helplessness()
    assert case_b.expected_helplessness()
    assert case_c.expected_helplessness()
    assert not case_d.expected_helplessness()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: emotional depression model (Seligman 1975 extension) — theory is
#   qualitative (fear → depression when uncontrollability is learned); no
#   quantitative structure to model
# uncovered: Weiss norepinephrine depletion hypothesis detail — biochemical
#   mechanism not reducible to simple types; paper treats it as an open question
# uncovered: experimental neurosis literature (Pavlov, Liddell, Masserman) —
#   cited as convergent evidence but not directly modeled; uncontrollability
#   not manipulated explicitly in those paradigms
# uncovered: Glass & Singer urban-noise studies — illustrate perceived-control
#   point; adequately captured by the Expectation dataclass above
# uncovered: developmental effects (Hannum, Rosellini & Seligman weaning data)
#   — finding is: early inescapable shock produces adult helplessness; no
#   additional structure beyond the main model
# uncovered: appetitive analogue details (Engberg/Welker pigeon autoshaping) —
#   mechanistic debate about autoshaping vs. instrumental; adequately captured
#   in GENERALIZATION_FINDINGS list
