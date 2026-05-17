"""
Silver, Singh, Precup & Sutton (2021) — "Reward is Enough"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


# ── Central Hypothesis ────────────────────────────────────────────────────────
# Paper §Hypothesis: "Intelligence, and its associated abilities, can be understood
# as subserving the maximisation of reward by an agent acting in its environment."
# Corollary: "reward is enough to drive behaviour that exhibits abilities studied
# in natural and artificial intelligence."
# This is a monist claim: a *single* reward signal in a sufficiently complex
# environment will *implicitly demand* the development of all cognitive abilities.

# ── The Two-Part Argument ─────────────────────────────────────────────────────
# Paper §Hypothesis (slide 2 in extracted.md):
# (i)  Environments are complex enough to require sophisticated abilities.
# (ii) Maximising reward in such environments demands those abilities.
# Therefore reward maximisation *contains* the goals of intelligence.

@dataclass
class RewardSufficiencyArgument:
    """
    Formal structure of the paper's central argument.
    environment_is_complex → reward_demands_intelligence → reward_is_enough.
    """
    environment_is_complex:           bool = True  # environment needs sophisticated behavior
    reward_demands_intelligence:      bool = True  # any reward-maximising policy must develop it
    reward_contains_goals_of_agi:     bool = True  # implication of (i) + (ii)

    def conclusion(self) -> str:
        if self.environment_is_complex and self.reward_demands_intelligence:
            return "Reward maximisation is sufficient for AGI in complex environments."
        return "Insufficient conditions met."


# ── Intelligence Abilities Claimed to Follow from Reward Maximisation ─────────
# Paper: one section per ability, each with the same structure:
# "X may instead be understood as implemented by maximising cumulative reward."

class IntelligenceAbility(str, Enum):
    KNOWLEDGE    = "knowledge_and_learning"   # §"Reward is enough for knowledge and learning"
    PERCEPTION   = "perception"               # §"Reward is enough for perception"
    SOCIAL       = "social_intelligence"      # §"Reward is enough for social intelligence"
    LANGUAGE     = "language"                 # §"Reward is enough for language"
    GENERALISATION = "generalisation"         # §"Reward is enough for generalisation"
    IMITATION    = "imitation"                # §"Reward is enough for imitation"


@dataclass
class AbilityImplication:
    """
    Each ability is argued to be an emergent consequence of reward maximisation
    in environments that demand it (paper, one section per ability).
    """
    ability:            IntelligenceAbility
    demand_argument:    str   # why this ability is demanded by complex environments
    reward_mechanism:   str   # how reward maximisation produces this ability


def build_implications() -> list[AbilityImplication]:
    """
    Build the full list of ability implications (paper §§ "Reward is enough for X").
    Each follows the same template: environment demands ability → reward produces it.
    """
    return [
        AbilityImplication(
            ability          = IntelligenceAbility.KNOWLEDGE,
            demand_argument  = "Environment may require both innate and acquired knowledge; "
                               "reward-maximiser adapts its knowledge to its circumstances.",
            reward_mechanism = "Knowledge = information internal to agent needed to select actions; "
                               "agent acquires knowledge because it improves expected return.",
        ),
        AbilityImplication(
            ability          = IntelligenceAbility.PERCEPTION,
            demand_argument  = "Human world requires visual, aural, somatosensory, proprioceptive "
                               "perception to accumulate rewards; perception is not free.",
            reward_mechanism = "Perception subserves reward: sensing what is needed to act well. "
                               "Action and observation are intertwined in active perception.",
        ),
        AbilityImplication(
            ability          = IntelligenceAbility.SOCIAL,
            demand_argument  = "Environments containing other agents require understanding "
                               "and influencing those agents to achieve greater cumulative reward.",
            reward_mechanism = "Social intelligence = anticipating and influencing other agents' "
                               "behaviour from the perspective of a single reward-maximising agent.",
        ),
        AbilityImplication(
            ability          = IntelligenceAbility.LANGUAGE,
            demand_argument  = "Rich environments demand language as a consequence-producing "
                               "action; language is purposeful, not just a labelling system.",
            reward_mechanism = "Language = complex sequences of actions on observations that "
                               "influence other agents; all aspects emerge from reward pursuit.",
        ),
        AbilityImplication(
            ability          = IntelligenceAbility.GENERALISATION,
            demand_argument  = "Complex environments present varied states that overlap and "
                               "recur at different time-scales; efficient reward accumulation "
                               "requires reusing past experience.",
            reward_mechanism = "Generalisation = maximising reward in a continuing stream "
                               "where future states differ from past ones.",
        ),
        AbilityImplication(
            ability          = IntelligenceAbility.IMITATION,
            demand_argument  = "Other agents are integral parts of the environment; "
                               "observing them can accelerate skill acquisition.",
            reward_mechanism = "Imitation = observational learning driven by a single agent's "
                               "reward from an environment that contains other agents as parts.",
        ),
    ]


# ── Reinforcement Learning Agent as the Proposed Solution ─────────────────────
# Paper §"Reinforcement learning agents": agents that learn from ongoing experience
# how to maximise reward are "the most natural approach" and "perhaps the only
# feasible solutions" in complex environments.

class RLAgent(Protocol):
    """
    General RL agent that continually adapts behaviour to improve cumulative reward.
    Paper claims: "any abilities that are repeatedly demanded by its environment
    must ultimately be produced in the agent's behaviour."
    """

    def observe(self, state: object, reward: float) -> None:
        """Update internal model / policy from new experience."""
        ...

    def act(self, state: object) -> object:
        """Select action to maximize expected future cumulative reward."""
        ...


# ── Squirrel / Kitchen Robot Example ──────────────────────────────────────────
# Paper §"Example: Squirrel and Kitchen Robot":
# Squirrel maximises a single survival/reproduction reward → develops foraging,
# caching, social, locomotion, etc. as demanded by the environment.
# Kitchen robot maximises meal-preparation reward → develops perception, planning,
# manipulation, social skills, etc.

@dataclass
class EnvironmentDemands:
    """
    What cognitive abilities the environment implicitly requires for reward maximisation.
    Paper: abilities are not designed in — they emerge from the reward + environment pair.
    """
    agent_type:           str            # "squirrel" or "kitchen_robot"
    environment:          str            # description of environment complexity
    demanded_abilities:   list[str]      # abilities that must emerge to maximise reward
    single_reward_signal: str            # the one reward the agent is trying to maximise


def squirrel_example() -> EnvironmentDemands:
    """Paper's squirrel example: survival/reproduction reward in a rich ecological niche."""
    return EnvironmentDemands(
        agent_type           = "squirrel",
        environment          = "woodland ecological niche with predators, seasons, conspecifics",
        demanded_abilities   = [
            "foraging_and_caching",
            "predator_detection",
            "navigation",
            "social_signalling",
            "seasonal_planning",
        ],
        single_reward_signal = "survival_and_reproduction",
    )


def kitchen_robot_example() -> EnvironmentDemands:
    """Paper's kitchen robot example: meal-preparation reward in a real kitchen."""
    return EnvironmentDemands(
        agent_type           = "kitchen_robot",
        environment          = "unstructured kitchen with humans, varied tasks, physical objects",
        demanded_abilities   = [
            "visual_perception",
            "manipulation",
            "recipe_understanding",
            "social_coordination",
            "planning_under_uncertainty",
        ],
        single_reward_signal = "successful_meal_preparation",
    )


# ── The Evolution Analogy ─────────────────────────────────────────────────────
# Paper §Discussion: "Somehow like the process of evolution."
# Evolution is a reward-maximising process (reward = reproductive fitness)
# that produced intelligence without explicitly designing it.
# Limitation acknowledged in paper: "How to build such agent? How to design the
# reward function?" — the hypothesis is a direction, not a complete algorithm.

@dataclass
class EvolutionAnalogy:
    """
    Structural parallel between evolution and reward-maximising RL (paper §Discussion).
    Both are undirected search processes that produce intelligence as a side-effect.
    """
    process:      str   # "evolution" or "reinforcement_learning"
    reward_proxy: str   # "reproductive_fitness" or "cumulative_environment_reward"
    emergent:     str   # "biological_intelligence" or "artificial_general_intelligence"
    limitation:   str   # what the analogy doesn't tell us


def evolution_analogy() -> EvolutionAnalogy:
    return EvolutionAnalogy(
        process      = "evolution",
        reward_proxy = "reproductive_fitness",
        emergent     = "biological_intelligence",
        limitation   = "We cannot wait geological time-scales; design of reward function is non-trivial.",
    )


def rl_analogy() -> EvolutionAnalogy:
    return EvolutionAnalogy(
        process      = "reinforcement_learning",
        reward_proxy = "cumulative_environment_reward",
        emergent     = "artificial_general_intelligence",
        limitation   = "No theoretical guarantee on sample efficiency; reward design is open problem.",
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sufficiency_argument() -> None:
    # If both premises hold, conclusion follows
    arg = RewardSufficiencyArgument()
    assert "sufficient" in arg.conclusion()


def test_example_ability_implications() -> None:
    # All six ability types are covered
    implications = build_implications()
    covered = {impl.ability for impl in implications}
    expected = set(IntelligenceAbility)
    assert covered == expected


def test_example_squirrel_environment() -> None:
    # Complex environment demands multiple abilities from single reward signal
    squirrel = squirrel_example()
    assert len(squirrel.demanded_abilities) >= 4
    assert squirrel.single_reward_signal == "survival_and_reproduction"


def test_example_evolution_rl_parallel() -> None:
    # Both evolution and RL have the same structural property:
    # undirected search in space of behaviors, guided by a fitness/reward signal
    evo = evolution_analogy()
    rl  = rl_analogy()
    # Both face the same core limitation: we don't know how to design the reward
    assert "reward" in rl.limitation.lower() or "sample" in rl.limitation.lower()
    assert "time" in evo.limitation.lower()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proof that reward is sufficient — the paper makes a philosophical
#            argument, not a mathematical proof; no formal derivation is provided
# uncovered: specific RL algorithm — paper is agnostic; "perhaps using as-yet-
#            undiscovered algorithms" (§"Reinforcement learning agents")
# uncovered: the reward function design problem — explicitly left open;
#            "How to design the reward function?" is listed as a limitation
# uncovered: benchmark proposals — paper does not propose benchmarks;
#            it acknowledges this as a gap ("Lack of detail" in Discussion)
# uncovered: AlphaZero example — paper cites it as a "broadly capable" RL agent;
#            its internals are not the paper's contribution
