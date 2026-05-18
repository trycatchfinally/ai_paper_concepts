"""
Skinner (1953) — "Science and Human Behavior" (chapter: Operant Behavior)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

# --- Core distinction: respondent vs. operant behavior ---

class BehaviorClass(Enum):
    RESPONDENT = "elicited_by_prior_stimulus"    # Pavlovian; reflex-like
    OPERANT    = "emitted_operates_on_environment"  # Skinner's focus; defined by consequence


# --- Operant and reinforcer ---

@dataclass
class Operant:
    """
    A *class* of responses defined by the property on which reinforcement is contingent,
    not a single response instance (p.85 of the chapter).
    Example: 'raising the head above line H' — defined by height, not by individual muscular act.
    """
    name: str
    defining_property: str    # the physical property that determines whether reinforcement follows
    base_rate: float          # responses per minute before conditioning


@dataclass
class Reinforcer:
    """
    An event whose contingent presentation following a response increases response frequency.
    Classification into positive/negative is based on whether the stimulus is presented or removed (p.73).
    """
    label: str
    is_positive: bool         # True: add stimulus (food); False: remove aversive stimulus
    is_conditioned: bool      # True: acquired reinforcing power through pairing (p.76)
    is_generalized: bool      # True: paired with multiple primary reinforcers (p.78)


# --- Operant conditioning ---

@dataclass
class ConditioningSession:
    """
    The basic experimental unit: expose an organism to a contingency of reinforcement
    and observe the change in response frequency (p.59–62).
    """
    organism_id: str
    operant: Operant
    reinforcer: Reinforcer
    responses_emitted: list[float] = field(default_factory=list)  # timestamps in seconds
    reinforcements_delivered: list[float] = field(default_factory=list)

    def response_rate(self) -> float:
        """
        Rate of response is the primary dependent variable in operant analysis.
        Skinner replaces Thorndike's escape-time measure with this continuous measure (p.59–62).
        """
        if not self.responses_emitted:
            return 0.0
        duration_s = max(self.responses_emitted) - min(self.responses_emitted)
        if duration_s == 0:
            return 0.0
        return len(self.responses_emitted) / (duration_s / 60.0)   # per minute


def stamp_in_operant(
    current_rate: float,
    reinforcement_delivered: bool,
    deprivation_level: float,
) -> float:
    """
    Operant conditioning: making a consequence contingent on a response increases
    the probability (operationalized as rate) of that response class (p.62).
    deprivation_level: 0.0–1.0; high deprivation increases the frequency of conditioned response (p.107).
    """
    if reinforcement_delivered:
        return current_rate * (1 + 0.5 * deprivation_level)
    return current_rate


# --- Operant extinction ---

def extinction_curve(
    initial_rate: float,
    n_sessions: int,
    resistance: float = 1.0,
) -> list[float]:
    """
    When reinforcement is withheld, response rate declines — operant extinction (p.109–113).
    resistance encodes history of reinforcement: longer histories → slower extinction.
    The curve is smooth and orderly, unlike the abrupt all-or-none appearance of learning (p.113).
    """
    rates: list[float] = []
    for i in range(n_sessions):
        rate = initial_rate * (resistance / (resistance + i))
        rates.append(round(rate, 3))
    return rates


def intermittent_reinforcement_resistance(
    total_reinforcements: int,
    schedule: str,
) -> float:
    """
    Intermittent reinforcement produces greater resistance to extinction than
    continuous reinforcement with the same total number of reinforcers (p.123).
    schedule: "continuous" | "intermittent"
    """
    if schedule == "continuous":
        return float(total_reinforcements)
    elif schedule == "intermittent":
        return float(total_reinforcements) * 3.0   # rough multiplier; paper cites 10,000 responses
    return float(total_reinforcements)


# --- Reinforcer taxonomy ---

class ReinforcerType(Enum):
    PRIMARY_POSITIVE   = "food_water_sexual_contact"      # biological primary (p.73)
    PRIMARY_NEGATIVE   = "remove_loud_noise_shock_cold"   # aversive removal (p.73)
    CONDITIONED        = "paired_with_primary"            # light before food (p.76)
    GENERALIZED        = "exchangeable_for_many_primaries" # money, attention, approval (p.78–80)


GENERALIZED_REINFORCERS: list[dict[str, str]] = [
    {"name": "attention",    "mechanism": "paired with many primary reinforcers via social behavior", "notes": "p.78–79"},
    {"name": "affection",    "mechanism": "especially connected with sexual contact + generalized",    "notes": "p.79"},
    {"name": "approval",     "mechanism": "social; delivered contingently on behavior",                "notes": "p.79"},
    {"name": "submission",   "mechanism": "coercion result; bully reinforced by signs of cowardice",  "notes": "p.79"},
    {"name": "money",        "mechanism": "exchangeable for primary reinforcers of great variety",    "notes": "p.80 — 'generalized reinforcer par excellence'"},
    {"name": "token_grades", "mechanism": "educational tokens; exchangeable for further tokens",       "notes": "p.80"},
]


# --- Conditioned reinforcement ---

def condition_reinforcer(
    neutral_stimulus: str,
    primary_reinforcer: str,
    n_pairings: int,
    max_pairings: int = 50,
) -> float:
    """
    A neutral stimulus acquires reinforcing power through repeated pairing with
    a primary reinforcer (Pavlovian pairing, applied to reinforcing function, p.76).
    Returns conditioned reinforcing power as a fraction of primary reinforcer strength.
    """
    return min(1.0, n_pairings / max_pairings)


# --- Superstitious behavior (p.83–86) ---

@dataclass
class SuperstitionExperiment:
    """
    Food delivered every 15 seconds regardless of behavior.
    Whatever behavior was in progress at food delivery gets accidentally reinforced.
    Eventually one behavior dominates — 'superstitious' (p.83–84).
    """
    interval_s: float    # delivery interval; 15s → superstition likely; 60s → less likely
    observed_behaviors: list[str]   # behaviors emitted by the pigeon


def accidental_conditioning_likely(interval_s: float) -> bool:
    """
    At short intervals (15s) the effect of one reinforcement carries to the next;
    superstition reliably emerges. At 60s, effect dissipates before next delivery (p.84–85).
    """
    return interval_s <= 20.0


def superstitious_topography(behaviors: list[str], reinforcement_times: list[float], response_times: list[float]) -> str:
    """
    Stub: in a real implementation, find the behavior with highest temporal proximity
    to food delivery. Here we return the first behavior for illustration only.
    """
    if not behaviors:
        return "none"
    return behaviors[0]   # whichever happened to co-occur with the first delivery


# --- Goals, purposes, final causes (p.86–89) ---

def purpose_as_history(
    current_behavior: str,
    past_reinforced_outcome: str,
) -> str:
    """
    Skinner's eliminativist account of purpose (p.86–87):
    'He behaves because of consequences which *have* followed similar behavior in the past.'
    Purpose is not a current mental entity; it is shorthand for a reinforcement history.
    """
    return (
        f"'{current_behavior}' is not directed toward a future goal. "
        f"It occurs because '{past_reinforced_outcome}' has followed similar responses before."
    )


# --- Deprivation and response frequency ---

@dataclass
class DeprivationState:
    """
    Deprivation controls response frequency after conditioning (p.105–107).
    The *effect* of reinforcement does not depend on deprivation level,
    but the *frequency* of the conditioned response does.
    """
    substance: str       # "food", "water", etc.
    hours_deprived: float

    def moderate(self) -> bool:
        """Optimal deprivation: strong enough to motivate, not so extreme as to disrupt."""
        return 4.0 <= self.hours_deprived <= 24.0


# --- Example / test ---

def test_example_operant_conditioning() -> None:
    """
    Pigeon head-raise experiment (p.62–63):
    reinforce progressively higher head positions → rapid change in behavior.
    """
    op = Operant(
        name="head_raise",
        defining_property="height_above_line_H",
        base_rate=2.0,   # rare initially
    )
    food = Reinforcer(label="food", is_positive=True, is_conditioned=False, is_generalized=False)
    session = ConditioningSession(organism_id="pigeon_01", operant=op, reinforcer=food)

    # After several reinforcements, rate climbs
    current_rate = op.base_rate
    deprivation = 0.8   # pigeon is hungry
    for _ in range(10):
        current_rate = stamp_in_operant(current_rate, reinforcement_delivered=True, deprivation_level=deprivation)
    assert current_rate > op.base_rate * 2

    # Extinction: reinforcement withheld — rate declines smoothly
    ext_curve = extinction_curve(initial_rate=current_rate, n_sessions=20, resistance=2.0)
    assert ext_curve[0] > ext_curve[-1]
    assert ext_curve[0] > ext_curve[1]   # immediately begins to decline


def test_example_superstition() -> None:
    """15-second fixed-time food delivery → accidental reinforcement."""
    exp = SuperstitionExperiment(
        interval_s=15.0,
        observed_behaviors=["turn_left", "hop_foot_to_foot", "bow"],
    )
    assert accidental_conditioning_likely(exp.interval_s)
    assert not accidental_conditioning_likely(60.0)


def test_example_intermittent_resistance() -> None:
    continuous   = intermittent_reinforcement_resistance(50, "continuous")
    intermittent = intermittent_reinforcement_resistance(50, "intermittent")
    assert intermittent > continuous


def test_example_purpose_elimination() -> None:
    statement = purpose_as_history("walks to mailbox", "letter was posted")
    assert "history" in statement or "followed" in statement


# uncovered: schedules of reinforcement (Chapter VI referenced on p.123) —
#   fixed-ratio, variable-ratio, fixed-interval, variable-interval; not detailed in this chapter
# uncovered: stimulus control (Chapter VII referenced on p.107) —
#   discriminative stimuli (S-delta) that gate operant emission
# uncovered: punishment (Chapter XII referenced on p.70, 73) —
#   presented negative reinforcer or removed positive; Skinner questions its effectiveness;
#   full treatment is outside this chapter
# uncovered: verbal behavior as operant — Skinner treats language as operant behavior
#   in Chapter XVI; referenced but not developed in this excerpt
