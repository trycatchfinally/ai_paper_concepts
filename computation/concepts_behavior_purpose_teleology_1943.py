"""
Rosenblueth, Wiener, and Bigelow (1943) — "Behavior, Purpose and Teleology"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

# ── Top-level behavioristic framework ─────────────────────────────────────────

# Paper: "the behavioristic approach consists in the examination of the OUTPUT of
# the object and the relations of this output to the INPUT."
# Functional analysis (intrinsic structure) is explicitly excluded here.

@dataclass
class BehavioralObject:
    """
    Any object abstracted from its surroundings.
    Input = any external event that modifies the object.
    Output = any change the object produces in its surroundings.
    """
    name:  str
    input: float  = 0.0   # current external stimulus
    output: float = 0.0   # current response observable from outside


# ── Energy classification: active vs. passive ─────────────────────────────────

class EnergyMode(Enum):
    PASSIVE = auto()   # all output energy traceable to immediate input (e.g. thrown stone)
    ACTIVE  = auto()   # object is itself the source of output energy (stored energy released)


# ── Purposiveness classification ──────────────────────────────────────────────

class Purposiveness(Enum):
    PURPOSELESS = auto()   # no goal toward which behavior is directed (e.g. roulette)
    PURPOSEFUL  = auto()   # behavior interpretable as directed to a final condition/goal


# ── Feedback classification ───────────────────────────────────────────────────

class FeedbackType(Enum):
    NON_FEEDBACK     = auto()   # no signal from goal modifies behavior during act
    NEGATIVE_FEEDBACK = auto()  # error signal from goal continuously corrects behavior
    # paper also mentions positive feedback (amplifier sense) but distinguishes it as
    # NOT teleological — only negative feedback equates to teleological control


# ── Prediction order ──────────────────────────────────────────────────────────

class PredictionOrder(Enum):
    """
    Paper: predictive behavior subdivides by order.
    Order 0  = non-predictive (tropism; amoeba follows source position directly)
    Order 1  = cat chasing mouse — predicts path of one moving target
    Order 2  = throwing stone at moving target — predicts both target and projectile path
    Order 3+ = sling, bow and arrow; paper suggests mammals may be limited to low orders
    """
    NON_PREDICTIVE = 0
    FIRST_ORDER    = 1    # predict target's next position
    SECOND_ORDER   = 2    # predict target + one intermediate trajectory
    HIGHER         = 3    # paper notes humans may achieve these; other mammals likely cannot


# ── Full behavior taxonomy (Fig. in paper) ───────────────────────────────────

@dataclass
class BehaviorTaxonomy:
    """
    The paper's dichotomous classification tree reproduced as a dataclass.
    Each field corresponds to one level of the tree.
    """
    energy_mode:    EnergyMode
    purposiveness:  Purposiveness
    feedback:       Optional[FeedbackType]       = None   # None if purposeless
    prediction:     Optional[PredictionOrder]    = None   # None if non-feedback

    def is_teleological(self) -> bool:
        """
        Paper's refined definition: teleological = purposeful + negative-feedback.
        "Teleological behavior thus becomes synonymous with behavior controlled by
        negative feed-back."
        """
        return (
            self.purposiveness is Purposiveness.PURPOSEFUL
            and self.feedback is FeedbackType.NEGATIVE_FEEDBACK
        )


# ── The servomechanism: negative-feedback controller ─────────────────────────

@dataclass
class Servomechanism:
    """
    Paper: "The term servomechanisms has been coined precisely to designate machines
    with intrinsic purposeful behavior."
    A torpedo with a target-seeking mechanism is the canonical example.
    Error = current position minus goal position.
    Correction is proportional to error and has opposite sign (negative feedback).
    """
    goal:     float        # paper: "final condition" / "relatively specific goal"
    position: float = 0.0  # current state
    gain:     float = 1.0  # how strongly error is corrected each step

    def error(self) -> float:
        """Paper: 'margin of error at which the object stands at a given time
        with reference to a relatively specific goal.'"""
        return self.goal - self.position   # positive → below goal

    def step(self) -> None:
        """Single correction step: move toward goal by gain × error."""
        self.position += self.gain * self.error()


# ── Undamped feedback and oscillation ────────────────────────────────────────

@dataclass
class UndampedFeedbackSystem:
    """
    Paper: if feedback is inadequately damped it becomes positive for certain
    frequencies and the system oscillates away from the goal.
    Clinical parallel: cerebellar patient whose hand oscillates with increasing
    amplitude when trying to carry a glass to the mouth.
    """
    goal:        float
    position:    float = 0.0
    overshoot:   float = 1.5   # damping < 1 → oscillations grow

    def step(self) -> None:
        """Underdamped step: correction overshoots, causing growing oscillations."""
        self.position += self.overshoot * (self.goal - self.position)


# ── Extrapolative (predictive) behavior ──────────────────────────────────────

@dataclass
class PredictivePursuit:
    """
    Paper: "A cat starting to pursue a running mouse does not run directly toward
    the region where the mouse is at any given time, but moves toward an
    extrapolated future position."
    First-order prediction: estimate target's next position from its velocity.
    """
    pursuer_pos:  float = 0.0
    target_pos:   float = 10.0
    target_vel:   float = 1.0      # target moves at this rate per step
    pursuer_speed: float = 1.2     # pursuer is faster
    order:         PredictionOrder = PredictionOrder.FIRST_ORDER

    def predicted_target_pos(self, steps_ahead: int = 1) -> float:
        """Extrapolate target position (first-order: linear)."""
        return self.target_pos + self.target_vel * steps_ahead

    def step(self) -> None:
        """Move pursuer toward predicted position rather than current position."""
        aim = self.predicted_target_pos(steps_ahead=1)
        delta = aim - self.pursuer_pos
        move  = min(abs(delta), self.pursuer_speed) * (1 if delta > 0 else -1)
        self.pursuer_pos += move
        self.target_pos  += self.target_vel


# ── Machines vs. organisms: behavioristic equivalence ────────────────────────

@dataclass
class BehavioristicComparison:
    """
    Paper conclusion: "a uniform behavioristic analysis is applicable to both
    machines and living organisms, regardless of the complexity of the behavior."
    Structural/material differences are real (colloids vs. metals, ionic vs. electronic
    conduction, spatial vs. temporal multiplication) but irrelevant to the behavioral
    taxonomy.
    """
    entity:      str          # "machine" or "organism"
    taxonomy:    BehaviorTaxonomy
    # functional properties below are acknowledged but outside the behavioristic frame:
    primarily_colloidal: bool = False   # organisms yes, machines no
    spatial_multiplier:  bool = False   # organisms prefer spatial; machines prefer temporal


# ── Teleology rehabilitated ───────────────────────────────────────────────────

def is_teleological_without_final_cause(taxonomy: BehaviorTaxonomy) -> bool:
    """
    Paper's philosophical move: teleology need not imply final causation or
    indeterminism.  Redefine teleology as 'behavior controlled by negative feedback'
    and it becomes fully compatible with determinism.
    "Teleological behavior thus becomes synonymous with behavior controlled by
    negative feed-back, and gains therefore in precision by a sufficiently restricted
    connotation."
    """
    return taxonomy.is_teleological()


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_taxonomy_clock() -> None:
    # A clock: active (stores energy) but purposeless — no goal
    clock = BehaviorTaxonomy(
        energy_mode=EnergyMode.ACTIVE,
        purposiveness=Purposiveness.PURPOSELESS,
    )
    assert not clock.is_teleological()


def test_example_taxonomy_torpedo() -> None:
    # A torpedo with target-seeking mechanism: active, purposeful, negative-feedback
    torpedo = BehaviorTaxonomy(
        energy_mode=EnergyMode.ACTIVE,
        purposiveness=Purposiveness.PURPOSEFUL,
        feedback=FeedbackType.NEGATIVE_FEEDBACK,
        prediction=PredictionOrder.NON_PREDICTIVE,
    )
    assert torpedo.is_teleological()


def test_example_servomechanism_converges() -> None:
    # servo should move toward goal each step
    servo = Servomechanism(goal=10.0, position=0.0, gain=0.5)
    servo.step()
    assert servo.position == 5.0  # moved halfway
    servo.step()
    assert servo.position == 7.5  # converging


def test_example_undamped_oscillation() -> None:
    # undamped system overshoots goal and diverges
    sys = UndampedFeedbackSystem(goal=10.0, position=0.0, overshoot=1.5)
    sys.step()
    assert sys.position == 15.0   # overshot goal


def test_example_predictive_pursuit() -> None:
    # pursuer aims at extrapolated position, not current position
    cat = PredictivePursuit(pursuer_pos=0.0, target_pos=5.0, target_vel=1.0, pursuer_speed=2.0)
    predicted = cat.predicted_target_pos(steps_ahead=1)
    assert predicted == 6.0   # expects mouse at 6, not 5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: higher-order prediction (2nd, 3rd) formalisation — paper describes qualitatively, no algorithm given
# uncovered: sensory receptor limitations on prediction (bloodhound vs. visual tracking) — biological detail, not algorithmic
# uncovered: structural comparison (colloids vs. metals, ionic vs. electronic conduction) — materials science, not codeable behaviour
# uncovered: causality and determinism discussion — philosophical argument, code adds no insight
