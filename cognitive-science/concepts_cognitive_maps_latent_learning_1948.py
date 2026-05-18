"""
Tolman (1948) — "Cognitive Maps in Rats and Men"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

# --- Two theories of maze learning (§ introduction) ---

class LearningTheory(Enum):
    """
    The two schools Tolman contrasts throughout the paper (p.190–192).
    """
    STIMULUS_RESPONSE   = "telephone_switchboard"    # S-R school: synapses strengthened by contiguity or reinforcement
    FIELD_THEORY        = "map_control_room"         # Tolman's view: brain builds a cognitive map


# --- Cognitive map ---

@dataclass
class Location:
    """A point in the maze environment."""
    name: str
    x: float
    y: float


@dataclass
class CognitiveMap:
    """
    Tolman's central construct: a map-like internal representation that the rat builds
    of routes, paths, and environmental relationships (p.192–193).

    strip_map: narrow, single-path representation — fails when the path is blocked
    comprehensive_map: wide, allocentric representation — supports detour and shortcut
    """
    locations: dict[str, Location] = field(default_factory=dict)
    edges: list[tuple[str, str]] = field(default_factory=list)   # known connections
    is_comprehensive: bool = True   # vs. strip-like (p.193)

    def add_location(self, loc: Location) -> None:
        self.locations[loc.name] = loc

    def add_connection(self, a: str, b: str) -> None:
        self.edges.append((a, b))

    def knows_location(self, name: str) -> bool:
        return name in self.locations

    def euclidean_direction_to(self, from_name: str, to_name: str) -> float:
        """
        In a comprehensive map the organism can compute approximate direction to goal
        even when the trained-on path is blocked (spatial orientation experiment, p.203–205).
        Returns bearing in degrees (0 = east, 90 = north).
        """
        src = self.locations[from_name]
        dst = self.locations[to_name]
        return math.degrees(math.atan2(dst.y - src.y, dst.x - src.x))


# --- Latent learning (§1, p.194–196) ---

@dataclass
class LatentLearningResult:
    """
    Blodgett (1929) and Tolman & Honzik: rats explore without reward but acquire a map.
    The map manifests only when motivation is introduced (food placed at goal).
    Key finding: error curves drop abruptly on the day after first food reward (p.194–195).
    """
    group: str                   # e.g. "HR" (hungry+reward), "HNR" (hungry, no reward)
    errors_by_day: list[float]   # blind-alley entrances per day
    reward_introduced_day: int   # -1 if reward was never introduced

    def shows_latent_learning(self) -> bool:
        """
        Latent learning is demonstrated by a sudden drop in errors on the day reward is
        introduced, after flat performance during unrewarded exploration (p.173–174).
        """
        if self.reward_introduced_day < 1:
            return False
        if self.reward_introduced_day >= len(self.errors_by_day) - 1:
            return False
        pre  = self.errors_by_day[self.reward_introduced_day - 1]
        post = self.errors_by_day[self.reward_introduced_day + 1]
        return post < pre * 0.5   # 'astounding' drop criterion (p.169)


# --- Vicarious Trial and Error (§2, p.197–200) ---

@dataclass
class VTEEvent:
    """
    VTE (Vicarious Trial and Error): hesitating, looking-back-and-forth behavior at
    a choice point before committing to a path (Muenzinger, cited p.197).
    Tolman interprets VTE as active comparison of stimuli — evidence of map-building.
    """
    trial_number: int
    choice_point: str
    duration_ms: float   # how long the rat paused and sampled

def vte_pattern(vte_counts: list[int], learning_criterion_trial: int) -> str:
    """
    Empirical regularity from §2 (p.197–200):
    - VTE increases as the rat 'catches on' to the relevant dimension
    - VTE decreases after learning is established
    Returns a description of the observed pattern.
    """
    if not vte_counts:
        return "no data"
    peak_trial = vte_counts.index(max(vte_counts))
    if peak_trial <= learning_criterion_trial:
        return "VTE peaks at or before learning criterion — consistent with map-building"
    return "VTE peaks after criterion — atypical"


# --- Searching for the stimulus (§3, p.200–202, Hudson's experiment) ---

def searching_for_stimulus_experiment() -> dict[str, object]:
    """
    Hudson: rat is shocked while eating at a striped pattern; if the pattern disappears
    at shock onset, many rats fail to associate the pattern with shock.
    Interpretation: rats actively seek the stimulus *after* a consequence to update their map.
    This is inconsistent with passive S-R learning (p.201–202).
    """
    return {
        "condition_pattern_stays":   "strong avoidance learned (map updated)",
        "condition_pattern_removed": "many rats fail to learn — searched for stimulus but found none",
        "theoretical_import":        "cognitive map is actively constructed, not passively stamped",
    }


# --- Hypothesis formation (§4, p.202–203, Krech) ---

@dataclass
class RatHypothesis:
    """
    Krech's term: rats in an insoluble maze adopt systematic response strategies
    ('hypotheses') — choosing all-right, then all-left, then all-dark, etc.
    These are tentative cognitive maps tried one after another (p.202).
    """
    __test__: ClassVar[bool] = False   # not a pytest suite

    strategy: str        # e.g. "always_right", "always_dark", "alternating"
    trials_run: int
    success_rate: float

def hypothesis_sequence(strategies_tried: list[str]) -> str:
    """
    Rats cycle through hypotheses until one works or the problem is declared insoluble.
    Demonstrates that behavior is not a fixed chain of S-R bonds but a search process.
    """
    return f"Rat tried {len(strategies_tried)} strategies: {' → '.join(strategies_tried)}"


# --- Spatial orientation / sunburst experiment (§5, p.203–205) ---

@dataclass
class SunburstResult:
    """
    Tolman, Ritchie & Kalish: after learning a roundabout route to food,
    rats presented with a sunburst of radiating paths choose the one pointing
    most directly toward the (now absent) food location (p.203–204).
    """
    trained_path: str           # e.g. "A → table → CD → G"
    food_location: Location
    chosen_path_bearing: float  # degrees; 0 = east, 90 = north
    food_true_bearing: float    # bearing from choice table to food location

    def chose_correctly(self, tolerance_deg: float = 30.0) -> bool:
        """Rat is 'correct' if chosen bearing is within tolerance of food bearing."""
        diff = abs(self.chosen_path_bearing - self.food_true_bearing) % 360
        if diff > 180:
            diff = 360 - diff
        return diff <= tolerance_deg


# --- Strip vs. comprehensive maps and human implications (§ conclusion, p.205–209) ---

CONDITIONS_PRODUCING_STRIP_MAPS: list[str] = [
    "damaged brain",                          # p.206
    "inadequate environmental cues",          # p.206
    "overdose of repetitions on trained path",# p.206–207
    "too strong motivational conditions",     # p.207 — leads to fixation, regression
    "too intense frustration",                # p.207 — leads to displaced aggression
]

def map_breadth_hypothesis(motivation_level: float, frustration_level: float) -> str:
    """
    Tolman's clinical-social extension (p.207–209):
    excessive motivation or frustration → narrow strip maps → maladaptive behavior.
    Applies to rats and humans alike (regression, fixation, outgroup aggression).
    motivation_level, frustration_level: 0.0 (none) to 1.0 (extreme)
    """
    if motivation_level > 0.7 or frustration_level > 0.7:
        return "strip map — high risk of regression, fixation, or displaced aggression"
    return "comprehensive map — flexible, rational behavior likely"


# --- Example / test ---

def test_example_latent_learning() -> None:
    """Blodgett's three-group experiment (p.153–173)."""
    # Control group (HR): food every day — steady improvement
    hr  = LatentLearningResult("HR",  errors_by_day=[6.0, 5.5, 4.0, 3.0, 2.0, 1.0, 0.5], reward_introduced_day=-1)
    # Experimental group (HNR-R): no food days 1–10, food from day 11
    hnr_r = LatentLearningResult("HNR-R", errors_by_day=[6.1, 6.0, 5.9, 6.0, 5.8, 6.1, 6.0, 5.9, 6.0, 6.1, 2.0, 0.8], reward_introduced_day=10)

    assert not hr.shows_latent_learning()
    assert hnr_r.shows_latent_learning()


def test_example_spatial_orientation() -> None:
    """Sunburst experiment: rat chooses path closest to food location (p.203–205)."""
    food = Location("G", x=10.0, y=0.0)   # food was due east of the table
    result = SunburstResult(
        trained_path="A→table→CD→G",
        food_location=food,
        chosen_path_bearing=5.0,    # path 6 in Fig.17 — nearly due east
        food_true_bearing=0.0,      # east
    )
    assert result.chose_correctly()


def test_example_map_breadth() -> None:
    assert "strip map" in map_breadth_hypothesis(0.9, 0.1)
    assert "comprehensive" in map_breadth_hypothesis(0.2, 0.2)


# uncovered: VTE in discrimination vs. maze — the paper shows VTE patterns differ
#   depending on whether the rat already 'knows its instructions'; modeling the
#   full Minium experiment (p.305–310) would require a multi-phase trial structure
# uncovered: Spence & Lippitt Y-maze (p.196–222) — latent learning with food vs. water;
#   the crucial design detail is satiation during training; stub omitted for brevity
# uncovered: mathematical model of map breadth — Tolman sketches conditions qualitatively;
#   no quantitative model is proposed in the paper
