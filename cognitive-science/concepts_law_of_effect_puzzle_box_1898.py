"""
Thorndike (1898) — "Animal Intelligence: An Experimental Study of the Associate Processes in Animals"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field

# --- Core constructs ---

@dataclass
class PuzzleBox:
    """
    The enclosure used in Thorndike's experiments.
    An animal earns escape by performing a specific act (pull cord, press lever, step on platform).
    The apparatus isolates association-formation from observer influence (§ "method").
    """
    escape_act: str              # e.g. "pull loop", "press lever", "step on platform"
    food_visible_outside: bool = True


@dataclass
class Trial:
    """
    A single exposure of the animal to the puzzle box.
    The key measurement is escape_time_s — plotted to produce a 'learning curve'.
    """
    trial_number: int
    escape_time_s: float         # seconds taken to escape; None if animal failed to escape
    succeeded: bool


@dataclass
class LearningRecord:
    """
    The sequence of trials for one animal in one box.
    Thorndike's 'learning curve' is the graph of escape_time_s across trial_number.
    """
    animal_id: str
    box: PuzzleBox
    trials: list[Trial] = field(default_factory=list)

    def is_association_perfect(self, threshold_s: float = 2.0) -> bool:
        """
        Association is 'perfect' when escape time becomes practically constant and very short.
        Thorndike declares learning complete at this point (§ method section).
        """
        if len(self.trials) < 3:
            return False
        recent = self.trials[-3:]
        return all(t.succeeded and t.escape_time_s <= threshold_s for t in recent)


# --- Law of Effect ---

def stamp_in(connection_strength: float, reward_received: bool, rate: float = 0.1) -> float:
    """
    Thorndike's Law of Effect: a connection between a sense-impression and an impulse
    is strengthened ('stamped in') when followed by a satisfying consequence.
    Weakened when followed by an annoying consequence.

    connection_strength: current strength of the stimulus→response bond
    reward_received: whether the response was followed by food / escape
    rate: learning rate (not in the paper; added for illustration only)
    """
    if reward_received:
        return min(1.0, connection_strength + rate)   # stamped in
    else:
        return max(0.0, connection_strength - rate)   # stamped out


def escape_probability(connection_strength: float) -> float:
    """
    Probability that the animal emits the correct escape response on the next trial.
    As connection_strength approaches 1.0, the animal escapes immediately every time.
    """
    return connection_strength


# --- Methodological critique of anecdote-based research (§ introduction) ---

def anecdote_bias(observed_events: list[str], reported_events: list[str]) -> float:
    """
    Thorndike's core criticism: anecdote collectors report only the 'marvelous'
    subset of behavior, inflating apparent animal intelligence.
    Returns the proportion of events that are filtered in (selection bias).
    """
    if not observed_events:
        return 0.0
    reported_set = set(reported_events)
    return len(reported_set & set(observed_events)) / len(observed_events)


def controlled_experiment_advantages() -> list[str]:
    """
    Thorndike's argument for experiment over anecdote (§ method section).
    Returns the methodological advantages he enumerates.
    """
    return [
        "conditions can be repeated at will",
        "multiple animals can be tested (typ. results, not individual peculiarities)",
        "observer influence eliminated — animal behavior is independent of experimenter",
        "learning curve is an objective, replicable artifact",
        "previous experience of animal is known and controlled",
    ]


# --- Learning curve analysis ---

def simulate_learning_curve(
    initial_time_s: float,
    asymptote_s: float,
    n_trials: int,
    decay: float = 0.3,
) -> list[float]:
    """
    Approximate the negatively-accelerated escape-time curve Thorndike observed.
    Real curves are noisy; this models the underlying trend.

    initial_time_s: first-trial escape time (or failure time if high)
    asymptote_s: minimum possible escape time once association is perfect
    decay: rate of improvement per trial
    """
    times: list[float] = []
    for t in range(n_trials):
        time = asymptote_s + (initial_time_s - asymptote_s) * math.exp(-decay * t)
        times.append(round(time, 2))
    return times


def is_negatively_accelerated(times: list[float]) -> bool:
    """
    A learning curve is negatively accelerated when early improvements are large
    and later improvements are small — the hallmark Thorndike sought to demonstrate.
    """
    if len(times) < 3:
        return False
    diffs = [times[i] - times[i + 1] for i in range(len(times) - 1)]
    # improvements should decrease over time
    return all(diffs[i] >= diffs[i + 1] for i in range(len(diffs) - 1))


# --- Subject types and motivational control ---

SUBJECT_MOTIVATIONS: dict[str, str] = {
    "cat":   "hunger (food visible outside box)",
    "dog":   "hunger (food visible outside box)",
    "chick": "dislike of loneliness (returns to other chicks)",
}


def uniform_motivation_check(animal_type: str, hours_since_last_feed: float) -> bool:
    """
    Thorndike insisted on 'utter hunger' as a uniform motive for cats and dogs.
    Without this control, confounding motivational variation would obscure results.
    """
    if animal_type == "chick":
        return True  # chicks use social isolation, not food deprivation
    return hours_since_last_feed >= 12.0


# --- Example / test ---

def test_example_puzzle_box() -> None:
    box = PuzzleBox(escape_act="pull loop")
    record = LearningRecord(animal_id="cat_01", box=box)

    # Simulate a typical cat: slow at first, faster with practice
    simulated_times = simulate_learning_curve(
        initial_time_s=300.0, asymptote_s=1.5, n_trials=30
    )
    assert is_negatively_accelerated(simulated_times)

    for i, t in enumerate(simulated_times):
        record.trials.append(Trial(
            trial_number=i + 1,
            escape_time_s=t,
            succeeded=True,
        ))

    assert record.is_association_perfect()

    # Law of Effect: repeated reward strengthens the connection
    strength = 0.1
    for _ in range(15):
        strength = stamp_in(strength, reward_received=True)
    assert strength > 0.9

    # Anecdote bias: only 2 of 100 events reported
    observed = [f"event_{i}" for i in range(100)]
    reported = ["event_99", "event_50"]   # the 'marvelous' ones
    assert anecdote_bias(observed, reported) == 0.02


# uncovered: imitation experiments — Thorndike mentions the method "lends itself
#   readily to experiments on imitation" but the 1898 extract does not present results
# uncovered: full taxonomy of box types — the paper references multiple escape mechanisms
#   across many boxes; modeling each adds no conceptual insight beyond the general case
# uncovered: instinct vs. association distinction — Thorndike's theoretical positioning
#   against 'reasoning' accounts; a philosophical argument, not a data structure
