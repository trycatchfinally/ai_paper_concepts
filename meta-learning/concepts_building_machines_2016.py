"""
Lake, Ullman, Tenenbaum & Gershman (2016) — "Building Machines That Learn and Think Like People"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

NOTE: This folder is named after the Schmidhuber 2010 paper but actually contains
the Lake et al. 2016 arXiv:1604.00289 paper "Building Machines That Learn and Think
Like People." The concepts file reflects the actual paper content.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Sequence


# ── Core Thesis ───────────────────────────────────────────────────────────────
# Paper §Intro: two contrasting computational approaches to intelligence.
# Statistical approach: prediction from patterns in data.
# Model-building approach: constructing structured causal models of the world.
# The paper argues that human-like learning requires the latter.

class ApproachToIntelligence(str, Enum):
    STATISTICAL    = "pattern_recognition"    # predict from statistical co-occurrence
    MODEL_BUILDING = "causal_model_building"  # construct causal theories; explain, plan


# ── Three Core Ingredients ────────────────────────────────────────────────────
# Paper §Intro "Overview of key ideas": human-like learning requires:
# 1. Developmental start-up software (intuitive physics + intuitive psychology)
# 2. Causal model building (theory learning)
# 3. Compositionality + learning-to-learn

@dataclass
class IntuitivePysics:
    """
    §3.1: Infants' core object concepts — persistence, solidity, coherence.
    Knowledge that objects: persist over time, cannot pass through each other,
    move along continuous trajectories. Available before language or schooling.
    """
    object_persistence: bool = True    # objects continue to exist when occluded
    object_solidity:    bool = True    # two objects cannot occupy the same space
    object_continuity:  bool = True    # objects move along connected paths


@dataclass
class IntuitivePsychology:
    """
    §3.2: Infants' theory of mind — agents have goals, beliefs, preferences.
    A child watching a game infers the avatar has agency and seeks reward/avoids punishment.
    This inference constrains what is good/bad in the environment.
    """
    agents_have_goals:   bool = True   # rational agent moves toward outcomes
    agents_have_beliefs: bool = True   # agent's behavior is explained by mental states
    agents_are_efficient: bool = True  # agents pursue goals via efficient means


# ── Causal Model Building ─────────────────────────────────────────────────────
# Paper §4: "The primary job of learning is to extend and enrich these models."
# Contrasts with pure pattern recognition: model-building requires explanation,
# not just prediction. "Scientists seek to explain nature, not simply predict it."

class CausalModel(Protocol):
    """Structured causal theory of a domain (paper §4)."""

    def predict(self, query: object) -> object:
        """Generate predictions from the causal model."""
        ...

    def explain(self, observation: object) -> object:
        """Infer causes given observed effects (inverting the model)."""
        ...

    def imagine(self, counterfactual: object) -> object:
        """Answer 'what if': reason about states that didn't occur."""
        ...

    def plan(self, goal: object) -> list[object]:
        """Select action sequence to reach a goal using the model."""
        ...


# ── Compositionality ──────────────────────────────────────────────────────────
# Paper §5: compositionality = meaning/structure of complex expressions
# derived from parts + rules. Key for productivity (infinite outputs from finite parts)
# and systematicity (understanding new combinations of known parts).

@dataclass
class CompositeRepresentation:
    """
    A representation built from primitives + composition rules (paper §5).
    Contrasted with distributed / holistic neural representations.
    """
    primitives:        set[str]           # atomic building blocks
    composition_rules: list[str]          # grammar or schema rules for combining
    current_structure: dict[str, object]  # current composed representation


def compose(
    primitives:        list[str],
    rule:              str,
) -> CompositeRepresentation:
    """
    Build a composite representation from parts using a rule (paper §5).
    Human generalization: understanding 'John loves Mary' implies understanding
    'Mary loves John' because the same primitives combine by the same rules.
    """
    return CompositeRepresentation(
        primitives        = set(primitives),
        composition_rules = [rule],
        current_structure = {"parts": primitives, "rule": rule},
    )


# ── Learning-to-Learn (Meta-Learning) ────────────────────────────────────────
# Paper §5: humans rapidly generalize from very few examples (one-shot learning)
# by reusing prior knowledge from related tasks.
# "Higher-level knowledge that spans tasks can be reused when learning new tasks" (§5).

@dataclass
class TaskLibrary:
    """
    Prior knowledge accumulated over many related tasks; supports fast generalization.
    Paper §5: learning-to-learn uses task structure shared across the library.
    """
    known_tasks:   list[str]        # previously learned tasks
    shared_priors: dict[str, float] # structural regularities extracted across tasks


def learn_new_task(
    library:       TaskLibrary,
    task:          str,
    examples:      Sequence[object],   # may be very few — even one
) -> float:
    """
    Fast learning enabled by prior task structure (paper §5).
    Returns accuracy proxy; more prior tasks → better few-shot generalization.
    """
    _ = examples
    leverage = min(len(library.known_tasks) / 10.0, 1.0)  # stub: scales with prior breadth
    return leverage


# ── Model-Free vs. Model-Based RL ─────────────────────────────────────────────
# Paper §6: humans combine model-based and model-free RL.
# Model-based: plan using causal model; flexible but slow.
# Model-free: cached policy; fast but inflexible.
# "Model-free algorithms can accelerate slow model-based inferences" (§6).

class RLMode(str, Enum):
    MODEL_BASED = "model_based"   # plan through causal model; generalizes to new goals
    MODEL_FREE  = "model_free"    # cached stimulus-response; fast but brittle


@dataclass
class HybridRLAgent:
    """
    Agent combining model-based and model-free learning (paper §6).
    Humans switch between modes based on time pressure, task familiarity, and stakes.
    """
    causal_model:   CausalModel | None   # mental model of the environment
    policy_cache:   dict[str, str]       # state → cached action (model-free)
    mode:           RLMode

    def act(self, state: str, time_limit: float) -> str:
        """Select action; fall back to model-free if time limit is tight."""
        if time_limit < 0.1 or self.causal_model is None:
            return self.policy_cache.get(state, "random")   # model-free: fast
        # model-based: slow but can handle novel goals
        plan = self.causal_model.plan(state)
        return str(plan[0]) if plan else "random"


# ── The Characters Challenge ──────────────────────────────────────────────────
# Paper §2.1: humans learn visual concepts from one example and can generate,
# parse into strokes, and recognize new instances. DNNs need 6000 examples.

@dataclass
class ConceptRepresentation:
    """
    A visual concept (e.g., a handwritten character) as a causal generative model.
    Paper §2.1: humans represent characters as structured sequences of pen strokes.
    """
    strokes:          list[str]   # ordered pen-stroke primitives (paper: structural description)
    relations:        list[str]   # spatial/temporal relations between strokes
    generation_prog:  str | None  # underlying program that produces the character


def parse_character(image: list[list[float]]) -> ConceptRepresentation:
    """
    Parse an image into its generative stroke description (paper §2.1 Fig. A-iii).
    Humans do this naturally; current NNs do not.
    Stub: returns a placeholder structure.
    """
    _ = image
    return ConceptRepresentation(
        strokes          = ["stroke_1", "stroke_2"],
        relations        = ["above"],
        generation_prog  = None,
    )


# ── The Frostbite Challenge ───────────────────────────────────────────────────
# Paper §2.2: DQN needs ~924 hours of play; humans grasp basics in minutes.
# Key difference: humans build a causal game model; DQN pattern-matches to reward.

@dataclass
class GameSchema:
    """
    High-level causal model of a game (paper §2.2).
    Humans infer this within minutes via intuitive physics + psychology.
    """
    goal:        str              # "build igloo by collecting ice floes"
    object_types: list[str]       # ["floe", "igloo", "hazard", "fish"]
    causal_rules: list[str]       # ["active_floe → igloo_progress", "hazard → death"]
    subgoals:    list[str]        # decomposed plan for achieving the goal


# ── Sample Efficiency Gap ─────────────────────────────────────────────────────
# Paper §2.2: DQN uses 924 hours; human novices match in ~15 minutes.
# This ~3500× gap is the paper's central empirical challenge for AI.

@dataclass
class LearningCurveComparison:
    """Quantifies the sample efficiency gap between humans and DQN (paper §2.2)."""
    human_minutes_to_competence:  float = 15.0      # empirical from authors' play sessions
    dqn_hours_to_competence:      float = 924.0     # DQN: 200M frames ÷ ~60 fps

    def sample_efficiency_ratio(self) -> float:
        """How many times more data does DQN need? Paper implies ~3500×."""
        return (self.dqn_hours_to_competence * 60) / self.human_minutes_to_competence


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_compositionality_systematicity() -> None:
    # Understanding "John loves Mary" → can understand "Mary loves John"
    # Same primitives + same composition rule → generalize immediately
    rep1 = compose(["John", "loves", "Mary"], "subject_verb_object")
    rep2 = compose(["Mary", "loves", "John"], "subject_verb_object")
    # Both use the same primitives (permuted) and same rule
    shared = rep1.primitives & rep2.primitives
    assert "loves" in shared   # the verb primitive is shared


def test_example_learning_to_learn() -> None:
    # More prior tasks → faster learning of new tasks (few-shot generalization)
    small_library = TaskLibrary(known_tasks=["task_A"],              shared_priors={})
    large_library = TaskLibrary(known_tasks=["task_A"] * 20,         shared_priors={})
    few_examples  = ["example_1"]
    acc_small = learn_new_task(small_library, "new_task", few_examples)
    acc_large = learn_new_task(large_library, "new_task", few_examples)
    assert acc_large >= acc_small


def test_example_sample_efficiency_gap() -> None:
    # DQN requires orders of magnitude more experience than humans
    gap = LearningCurveComparison()
    ratio = gap.sample_efficiency_ratio()
    assert ratio > 1000.0   # paper implies ~3500×


def test_example_hybrid_rl_agent() -> None:
    # Under time pressure, fall back to model-free (cached policy)
    agent = HybridRLAgent(
        causal_model = None,
        policy_cache = {"state_A": "action_X"},
        mode         = RLMode.MODEL_FREE,
    )
    action = agent.act("state_A", time_limit=0.05)
    assert action == "action_X"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: probabilistic program induction for character recognition — Lake et al.'s
#            prior work on Omniglot; requires probabilistic programming machinery
#            (Church, probabilistic PCFG) beyond stdlib
# uncovered: intuitive physics simulation engine — would require a physics sim;
#            the key idea (infants use physics priors) is captured by the dataclass
# uncovered: theory of mind / ToM experiments — behavioral paradigms from developmental
#            psychology; no computational structure to model beyond the dataclass sketch
# uncovered: DQN architecture details — paper discusses DQN only as a foil;
#            its internals are not the paper's contribution
# uncovered: transfer learning benchmarks — specific experimental results from §6;
#            the architectural principle (shared causal model) is captured above
