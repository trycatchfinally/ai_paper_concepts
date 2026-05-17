"""
Balleine (2001) — "Sensation, Incentive Learning, and the Motivational Control of Goal-Directed Action"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The extracted text corresponds to Dickinson & Balleine (1994), "Motivational Control of
Goal-Directed Action," which introduces the same incentive learning framework elaborated
in the 2001 paper. Concepts are drawn from that foundational text.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

# ── Motivational States ────────────────────────────────────────────────────────

class MotivationalState(Enum):
    """Primary drive states used throughout the paper's experiments."""
    HUNGRY      = auto()   # food-deprived; activates hunger system
    SATED       = auto()   # not food-deprived
    THIRSTY     = auto()   # water-deprived; activates thirst system
    SODIUM_DEPRIVED = auto()  # sodium appetite; activates Na-appetite system
    NONE        = auto()   # no explicit deprivation

# ── Goal-Directed Action Criteria (§ Goal-Directed Action) ────────────────────

@dataclass
class ActionStatus:
    """
    Represents the two empirical criteria used to classify whether an action
    is genuinely goal-directed (§ Goal-Directed Action).
    """
    meets_instrumental_criterion: bool  # sensitive to action–outcome contingency
    meets_goal_criterion: bool          # sensitive to current value of the outcome

def is_goal_directed(status: ActionStatus) -> bool:
    """An action is goal-directed iff BOTH criteria are satisfied (§ Goal-Directed Action)."""
    return status.meets_instrumental_criterion and status.meets_goal_criterion

# ── Outcome Representation ─────────────────────────────────────────────────────

@dataclass
class Outcome:
    """
    The terminal reinforcer of an instrumental action.
    Tracks both the raw food/fluid identity and the value currently assigned
    to it under a given motivational state (paper: 'incentive value').
    """
    name: str                        # e.g. "sucrose", "Noyes pellets", "saline"
    assigned_value: float = 0.0      # paper: activation level of the outcome unit (Fig. 1)
    has_been_devalued: bool = False   # set True after flavor-aversion or LiCl pairing

# ── Cathexis: Tolman's Motivational Connection (§ Tolmanian Cathexes) ─────────

@dataclass
class Cathexis:
    """
    Tolman's (1949a, 1949b) 'cathexis': an acquired connection (channel) between
    a motivational drive system and a representational unit for a goal-object.

    Positive cathexis: drive → outcome-unit   (raises incentive value)
    Negative cathexis: outcome-unit → disgust system  (lowers incentive value after re-exposure)

    Paper quote: "the innate or acquired connection (or channel) between the given drive
    … and the given type of goal-object." (Tolman 1949a, pp. 360–361)
    """
    source: str           # e.g. "hunger_system" or "outcome_unit"
    target: str           # e.g. "outcome_unit" or "disgust_system"
    strength: float       # connection weight; grows with experience
    polarity: int         # +1 = positive (excitatory), -1 = negative (inhibitory)

def outcome_value(outcome: Outcome, cathexes: list[Cathexis],
                  state: MotivationalState, hunger_activation: float) -> float:
    """
    Compute the current incentive value of an outcome as the net activation of
    its representational unit, mediated by active cathexes (§ Tolmanian Cathexes, Fig. 1).

    paper: 'value = activity of [outcome unit]'; hunger excites the unit via positive
    cathexis; disgust system inhibits it via negative cathexis after reexposure.
    """
    base = outcome.assigned_value
    net  = base
    for c in cathexes:
        if c.target == outcome.name:
            # hunger system drives excitation through positive cathexis
            net += c.polarity * c.strength * hunger_activation
    return net

# ── Incentive Learning (§ Incentive Learning) ─────────────────────────────────

@dataclass
class IncentiveLearningEvent:
    """
    Records a single incentive-learning episode: direct contact with an outcome
    while in a specific motivational state.

    paper: "incentive learning refers to the assignment of a value to an instrumental
    outcome through direct exposure to the outcome" (§ Dual-Process Theory).
    """
    outcome: Outcome
    state_during_exposure: MotivationalState
    value_assigned: float   # determined by hedonic/drive-reduction feedback at contact

def update_cathexis_strength(cathexis: Cathexis, event: IncentiveLearningEvent,
                              learning_rate: float = 0.1) -> Cathexis:
    """
    Cathexis acquisition: contiguous activation of drive system and outcome unit
    strengthens (or weakens) the connection.

    Positive case: hungry animal eats novel food → positive cathexis hunger→food grows.
    Negative case: devalued food re-contacted under disgust → negative cathexis grows.
    Paper: "formation of a connection between the food unit and the disgust system"
    (§ Tolmanian Cathexes).
    """
    delta = learning_rate * abs(event.value_assigned)
    new_strength = cathexis.strength + delta
    return Cathexis(
        source   = cathexis.source,
        target   = cathexis.target,
        strength = new_strength,
        polarity = cathexis.polarity,
    )

# ── Devaluation Paradigm (§ Tolmanian Cathexes) ───────────────────────────────

class DevaluationMethod(Enum):
    """Two mechanistically distinct routes to outcome devaluation (§ Incentive Learning)."""
    GASTRIC_MALAISE    = auto()   # LiCl isotonic; requires re-exposure for devaluation effect
    SOMATIC_DISCOMFORT = auto()   # LiCl hypertonic or shock; immediate devaluation via Pavlovian signal

@dataclass
class DevaluationProcedure:
    """
    Outcome devaluation test (Adams & Dickinson, 1981, cited throughout).

    Steps:
      1. Instrumental training (action → outcome).
      2. Devaluation treatment (LiCl or aversive pairing).
      3. Optional re-exposure to outcome in altered state (incentive learning window).
      4. Extinction test: measure action rate without outcome present.

    Key finding: devaluation via gastric malaise requires step 3 to reduce instrumental
    performance; somatic discomfort devaluation does not (§ Incentive Learning).
    """
    method: DevaluationMethod
    reexposure_occurred: bool        # whether step 3 was given
    test_state: MotivationalState    # motivational state during extinction test

def predicts_devaluation_effect(proc: DevaluationProcedure) -> bool:
    """
    Paper's prediction: a devaluation effect (reduced lever-pressing) occurs if
    (a) method is gastric malaise AND re-exposure occurred, OR
    (b) method is somatic discomfort (immediate Pavlovian signal, no re-exposure needed).
    """
    if proc.method == DevaluationMethod.SOMATIC_DISCOMFORT:
        return True
    return proc.method == DevaluationMethod.GASTRIC_MALAISE and proc.reexposure_occurred

# ── Resistance to Satiation (§ Resistance to Satiation) ──────────────────────

@dataclass
class MotivationalShiftExperiment:
    """
    Encodes the logic of upshift and downshift experiments (§ Resistance to Satiation,
    § Incentive Learning Revisited).

    paper finding: performance after a shift in deprivation level reflects the state
    at *training*, not the test state, unless the animal had prior incentive-learning
    exposure under the test state.
    """
    training_state: MotivationalState
    test_state:     MotivationalState
    prior_exposure_under_test_state: bool   # critical mediator of sensitivity to shift

def predicts_shift_sensitivity(exp: MotivationalShiftExperiment) -> bool:
    """
    Returns True if we expect instrumental performance to be sensitive to the
    motivational shift (i.e., performance will differ from the training-state baseline).
    Requires prior incentive learning under the test state.
    """
    return exp.prior_exposure_under_test_state

# ── Dual-Process Theory (§ Dual-Process Theory of Instrumental Motivation) ────

@dataclass
class PavlovianMotivationalInfluence:
    """
    Process 1: contextual/discriminative stimuli acquire motivational and cuing
    properties via their Pavlovian associations with outcomes during acquisition.

    Properties (§ Dual-Process Theory):
      - Modulation depends on relevance of associated outcome to current state.
      - Effect is direct: operates even without prior exposure to outcome in that state.
      - Explains the standard irrelevant-incentive effect (§ Pavlovian Motivational Process).
    """
    stimulus: str                # e.g. "contextual cues", "CS_sucrose"
    associated_outcome: Outcome
    motivational_relevance: float  # 0–1; 1 = outcome is currently relevant to state

@dataclass
class InstrumentalMotivationalInfluence:
    """
    Process 2: operates through the agent's knowledge of the action–outcome relation.
    Motivational states determine and control the value assigned to the outcome,
    but this assignment requires incentive learning — it is NOT automatic.

    paper: "the assignment is not automatic or direct but … depends upon the agent's
    past experience with the outcome in the relevant motivational state."
    (§ Dual-Process Theory)
    """
    action: str                  # e.g. "lever_press", "chain_pull"
    outcome: Outcome
    incentive_learning_history: list[IncentiveLearningEvent] = field(default_factory=list)

def instrumental_action_rate(infl: InstrumentalMotivationalInfluence,
                              current_state: MotivationalState,
                              cathexes: list[Cathexis],
                              hunger_activation: float) -> float:
    """
    Simplified model of action rate under the instrumental process.
    Rate is proportional to current outcome value (via cathexis-mediated activation),
    which in turn depends on incentive learning history.
    """
    val = outcome_value(infl.outcome, cathexes, current_state, hunger_activation)
    return max(0.0, val)

# ── Irrelevant-Incentive Effect (§ The Irrelevant-Incentive Effect) ───────────

@dataclass
class IrrelevantIncentiveSetup:
    """
    Encodes the Krieckhaus & Wolf (1968) / Dickinson paradigm:
    animal trained under one motivational state, tested under a different but
    related state (e.g., thirst → sodium appetite).

    paper finding: the effect depends on exposure to the relevant outcome during
    training, not on the instrumental contingency per se. It is mediated by the
    Pavlovian process, not incentive learning.
    """
    training_state:   MotivationalState
    test_state:       MotivationalState
    outcome_relevant_to_test: bool   # was the training outcome relevant to the test state?
    concurrent_training: bool        # trained with BOTH outcomes concurrently?

def predicts_irrelevant_incentive_effect(setup: IrrelevantIncentiveSetup) -> bool:
    """
    Effect appears when: outcome relevant to test state was present during training,
    AND training was not concurrent (concurrent equalizes Pavlovian cue associations).
    Paper: "what appears to be critical … is that the animal received simple exposure
    to the outcome relevant to the test state" (§ Pavlovian Motivational Process).
    """
    return setup.outcome_relevant_to_test and not setup.concurrent_training

# ── Outcome Value Functions (Two Roles of Motivational State) ─────────────────

def role_1_value_determination(state: MotivationalState,
                                outcome_palatability: float) -> float:
    """
    Role 1: Motivational state modulates hedonic/drive-reduction reaction at
    the moment of contact, determining what value gets assigned.
    (§ Incentive Learning — Determination of Outcome Value)

    paper: "exposure to a nutritious and/or palatable commodity will lead to the
    assignment of a higher value when the agent is hungry rather than sated."
    """
    multiplier = 1.5 if state in {MotivationalState.HUNGRY, MotivationalState.THIRSTY} else 0.5
    return outcome_palatability * multiplier

def role_2_value_control(trained_cathexes: list[Cathexis],
                          current_state: MotivationalState) -> float:
    """
    Role 2: Motivational state acquires conditional control over the already-assigned
    value so that performance adjusts to shifts in state.
    Requires prior incentive learning in both relevant states.
    (§ Incentive Learning — Control of Outcome Value)

    paper: "the second reflects the acquisition of control over the assigned value
    by the current motivational state."
    """
    # Stub: in a full model this would sum cathexis contributions gated by current state.
    # The key point is that control is learned, not immediate.
    state_relevant_cathexes = [
        c for c in trained_cathexes
        if c.source == current_state.name.lower() + "_system"
    ]
    if not state_relevant_cathexes:
        return 0.0
    return float(np.sum([c.strength * c.polarity for c in state_relevant_cathexes]))

# ── Bidirectional Test for Instrumental Control ───────────────────────────────

@dataclass
class BidirectionalAssay:
    """
    The critical empirical test for instrumental control: reverse the contingency
    and observe whether behavior reverses.

    Original: Grindley (1932) — guinea pigs reverse head-turn direction when
    action–outcome contingency reverses. Establishes that action is controlled by
    its relation to outcome, not by S–R habit.
    (§ Instrumental Criterion)
    """
    action_a: str          # e.g. "left_head_turn"
    action_b: str          # e.g. "right_head_turn"
    outcome: Outcome
    contingency_reversed: bool

def action_selected(assay: BidirectionalAssay) -> str:
    """Under true instrumental control, reversal of contingency reverses behavior."""
    if assay.contingency_reversed:
        return assay.action_b   # animal switches to previously non-rewarded action
    return assay.action_a

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_outcome_devaluation_requires_reexposure() -> None:
    # Balleine & Dickinson (1991): single LiCl (isotonic) pairing does not reduce
    # lever-pressing unless animal re-contacts the outcome after conditioning.
    sucrose = Outcome(name="sucrose", assigned_value=1.0)
    proc_no_reexposure = DevaluationProcedure(
        method=DevaluationMethod.GASTRIC_MALAISE,
        reexposure_occurred=False,
        test_state=MotivationalState.HUNGRY,
    )
    proc_with_reexposure = DevaluationProcedure(
        method=DevaluationMethod.GASTRIC_MALAISE,
        reexposure_occurred=True,
        test_state=MotivationalState.HUNGRY,
    )
    assert not predicts_devaluation_effect(proc_no_reexposure)
    assert predicts_devaluation_effect(proc_with_reexposure)
    _ = sucrose  # referenced to satisfy linters

def test_example_cathexis_hunger_shift() -> None:
    # Balleine (1992): rats trained sated on novel food press equally when
    # tested hungry vs. sated — no cathexis was formed, so hunger has no effect.
    noyes = Outcome(name="noyes_pellets", assigned_value=0.3)
    # No cathexis from hunger to outcome because animal was sated during training.
    cathexes: list[Cathexis] = []
    val_hungry = outcome_value(noyes, cathexes, MotivationalState.HUNGRY, hunger_activation=1.0)
    val_sated  = outcome_value(noyes, cathexes, MotivationalState.SATED,  hunger_activation=0.0)
    # Both equal base value — no hunger amplification without cathexis.
    assert val_hungry == val_sated

def test_example_preexposure_restores_sensitivity() -> None:
    # After preexposure to outcome while hungry (cathexis learning),
    # testing hungry should produce higher lever-pressing than testing sated.
    pellets = Outcome(name="noyes_pellets", assigned_value=0.5)
    pos_cathexis = Cathexis(
        source   = "hunger_system",
        target   = "noyes_pellets",
        strength = 0.8,
        polarity = +1,
    )
    val_hungry = outcome_value(pellets, [pos_cathexis], MotivationalState.HUNGRY, hunger_activation=1.0)
    val_sated  = outcome_value(pellets, [pos_cathexis], MotivationalState.SATED,  hunger_activation=0.0)
    assert val_hungry > val_sated

def test_example_somatic_devaluation_no_reexposure_needed() -> None:
    # Rescorla (1992) / Balleine & Dickinson (1992): hypertonic LiCl (somatic discomfort)
    # causes devaluation even without re-exposure to the outcome.
    proc = DevaluationProcedure(
        method=DevaluationMethod.SOMATIC_DISCOMFORT,
        reexposure_occurred=False,
        test_state=MotivationalState.HUNGRY,
    )
    assert predicts_devaluation_effect(proc)

def test_example_irrelevant_incentive_concurrent_abolishes() -> None:
    # Dickinson & Dawson (1987b): concurrent training with both outcomes equates
    # Pavlovian cue associations, abolishing the irrelevant-incentive effect.
    concurrent = IrrelevantIncentiveSetup(
        training_state=MotivationalState.HUNGRY,
        test_state=MotivationalState.THIRSTY,
        outcome_relevant_to_test=True,
        concurrent_training=True,
    )
    single_outcome = IrrelevantIncentiveSetup(
        training_state=MotivationalState.HUNGRY,
        test_state=MotivationalState.THIRSTY,
        outcome_relevant_to_test=True,
        concurrent_training=False,
    )
    assert not predicts_irrelevant_incentive_effect(concurrent)
    assert predicts_irrelevant_incentive_effect(single_outcome)

def test_example_bidirectional_assay_grindley() -> None:
    # Grindley (1932): guinea pig reverses head-turn when contingency is reversed,
    # establishing action as genuinely instrumental.
    carrot = Outcome(name="carrot", assigned_value=1.0)
    normal   = BidirectionalAssay("left_turn", "right_turn", carrot, contingency_reversed=False)
    reversed_ = BidirectionalAssay("left_turn", "right_turn", carrot, contingency_reversed=True)
    assert action_selected(normal)    == "left_turn"
    assert action_selected(reversed_) == "right_turn"

def test_example_negative_incentive_generalizes_across_states() -> None:
    # Lopez, Balleine & Dickinson (1992b): negative incentive learning (flavor-aversion
    # devaluation) generalizes across motivational states — unlike positive incentive
    # learning. Modelled here as: no state-gating on negative devaluation transfer.
    devalued = Outcome(name="sucrose", assigned_value=1.0, has_been_devalued=True)
    # After re-exposure (any state), devaluation spreads regardless of test state.
    for test_state in [MotivationalState.HUNGRY, MotivationalState.THIRSTY,
                        MotivationalState.SATED]:
        proc = DevaluationProcedure(
            method=DevaluationMethod.GASTRIC_MALAISE,
            reexposure_occurred=True,
            test_state=test_state,
        )
        assert predicts_devaluation_effect(proc)
    _ = devalued

def test_example_value_determination_vs_control() -> None:
    # Distinguishing Role 1 (value assigned at contact) from Role 2 (state controls value).
    # Role 1: hungry animal assigns higher value to same palatable food.
    high_val = role_1_value_determination(MotivationalState.HUNGRY,  outcome_palatability=1.0)
    low_val  = role_1_value_determination(MotivationalState.SATED,   outcome_palatability=1.0)
    assert high_val > low_val

    # Role 2: without relevant cathexes for the current state, control is 0.
    cathexes: list[Cathexis] = []
    ctrl = role_2_value_control(cathexes, MotivationalState.HUNGRY)
    assert ctrl == 0.0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: hedonic orofacial reactivity (Grill & Berridge 1985) — indirect
#   measure of palatability shift; requires simulation of consummatory response
#   patterns that adds no conceptual clarity beyond the incentive-value model.
# uncovered: sodium appetite / Krieckhaus & Wolf (1968) latent-learning details —
#   the paper discusses this primarily to argue it is Pavlovian, not instrumental;
#   that argument is captured in the IrrelevantIncentiveSetup model above.
# uncovered: discriminative vs. conditional control of motivational state (Capaldi
#   et al. 1981 H+/L- design) — would require a multi-schedule runway model;
#   the key point (motivational state acts as discriminative stimulus) is implicit
#   in role_2_value_control.
# uncovered: Pavlovian-instrumental transfer (PIT) multi-schedule design
#   (Dickinson & Dawson 1987a Table 1) — four-ply schedule simulation; the
#   Pavlovian explanation is captured by PavlovianMotivationalInfluence.
# uncovered: water-deprivation / cross-hunger covert incentive learning exception —
#   mechanistically subtle; left as a prose note in § Incentive Learning Revisited.
# uncovered: mathematical proofs / formal proofs of convergence — paper is
#   empirical, not formal; code would add no insight.
