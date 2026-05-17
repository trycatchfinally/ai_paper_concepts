"""
Ahn et al. (2022) — "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances"
(SayCan)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass


# ── Core Formulation ──────────────────────────────────────────────────────────
# §3: SayCan frames long-horizon task planning as two interacting probability models.
# π* = argmax_π  p(c_π | s, ℓ_π) · p(ℓ_π | i)
# where:
#   p(c_π | s, ℓ_π) = affordance: can skill π succeed given state s and description ℓ_π?
#   p(ℓ_π | i)      = LLM score: does skill π's description ℓ_π make sense given instruction i?

@dataclass
class SayCanObjective:
    """
    §3: the key formula combining language and affordance.
    Neither component alone suffices:
      - LLM alone: high-scoring skills may not be feasible in the current state.
      - Affordance alone: feasible skills may not be relevant to the instruction.
    Product of both: finds skills that are simultaneously plausible AND feasible.
    """
    llm_score:       float  # paper: p(ℓ_π | i) — LLM probability of skill description given instruction
    affordance_score: float  # paper: p(c_π | s, ℓ_π) — value function probability of success
    combined_score:  float  # paper: product of the two; argmax over skills

    @staticmethod
    def combine(llm_score: float, affordance_score: float) -> float:
        """§3: multiply rather than add — both factors must be positive for a skill to win."""
        return llm_score * affordance_score


# ── Skill Library ─────────────────────────────────────────────────────────────
# §4: SayCan operates over a fixed library of primitive skills.

@dataclass
class Skill:
    """
    §4: one primitive skill — an atomic robot behavior.
    Each skill has a natural language description ℓ_π for LLM scoring
    and a learned value function for affordance scoring.
    """
    skill_id:    int
    description: str   # paper: ℓ_π — e.g., "pick up the apple" or "move to the counter"
    family:      str   # paper: one of 7 families (pick, place, move, open/close, etc.)
    objects:     list[str]   # paper: which objects this skill can interact with


SKILL_LIBRARY_STATS: dict[str, int] = {
    "num_skills":   551,   # paper: 551 primitive skills total
    "num_families": 7,     # paper: 7 behavior families
    "num_objects":  17,    # paper: 17 objects in the office kitchen environment
}


# ── Affordance via Value Function ─────────────────────────────────────────────
# §3.1: affordance is modeled as the probability that a skill will succeed.
# Implemented as a TD-trained value function with sparse rewards.

@dataclass
class AffordanceValueFunction:
    """
    §3.1: the affordance model p(c_π | s, ℓ_π).
    Concretely: a RL value function V_π(s) estimating E[success | state s].
    Trained with sparse reward: r=1 if the skill completes successfully, r=0 otherwise.
    TD (temporal difference) learning; each skill has its own value function.

    Input: current state observation (RGB image, wrist camera, proprioception).
    Output: scalar in [0,1] — probability of successful skill completion.
    """
    policy_type: str  # paper: BC (behavior cloning) or RL; value function from RL
    reward_type: str  # paper: sparse binary — 1.0 on success, 0.0 otherwise
    # Paper: ~11 robot demonstrations per skill, augmented with RL fine-tuning.


# ── LLM Scoring ───────────────────────────────────────────────────────────────
# §3.2: score each skill description using the LLM in a constrained-generation setting.

@dataclass
class LLMScoring:
    """
    §3.2: the LLM (PaLM 540B) generates probabilities for skill descriptions.
    Method: constrained generation — LLM is given the instruction i and prompted
    to continue with a skill description; p(ℓ_π | i) is the LLM's probability
    for the specific skill text ℓ_π.

    Implementation: give LLM a few-shot prompt with task examples,
    then compute p(ℓ_π | few_shot_context + i) for each skill ℓ_π.
    """
    llm_name:       str   # paper: PaLM 540B (also tested with smaller LLMs)
    few_shot_demos: int   # paper: few-shot examples in prompt for constrained generation
    # "Constrained generation" = enumerate all 551 skills; pick highest p(ℓ_π | i).


def llm_score_skills(
    instruction:   str,
    skill_descs:   list[str],          # ℓ_π for each skill
    llm_log_probs: list[float],        # log p(ℓ_π | prompt + instruction) per skill
) -> list[float]:
    """
    §3.2: convert log-probabilities to probabilities; these become the LLM factor.
    """
    return [math.exp(lp) for lp in llm_log_probs]


# ── Iterative Skill Selection ─────────────────────────────────────────────────
# §3.3: task execution is a planning loop — select one skill at a time.

@dataclass
class PlanningStep:
    """
    §3.3: one step of the iterative SayCan planning loop.
    History accumulates previously executed skills.
    At each step: score all skills → select argmax → execute → update state.
    Loop terminates when "done" skill is selected.
    """
    step_index:       int
    current_state:    str         # description of current robot/environment state
    history:          list[str]   # paper: previously executed skill descriptions
    selected_skill:   str         # argmax of combined scores
    success:          bool        # whether the selected skill executed successfully


@dataclass
class PlanningLoop:
    """
    §3.3: the full iterative planning loop.
    SayCan is greedy at each step — no lookahead or beam search.
    The LLM conditions on history via prompt: i + [prev skills] + [next skill?].
    """
    instruction:  str            # high-level task in natural language
    max_steps:    int            # paper: up to 10 skills per task
    done_signal:  str            # paper: "done" — special skill that terminates the loop
    # Greedy is justified because: (1) skills are short, (2) affordance is Markovian.


def iterative_planning(
    instruction:     str,
    skills:          list[Skill],
    affordance_fn:   object,    # callable: (state, skill) → float
    llm_score_fn:    object,    # callable: (instruction, history, skill) → float
    max_steps:       int = 10,
) -> list[str]:
    """
    §3.3: pseudocode for the SayCan planning loop.
    Returns the ordered list of selected skill descriptions.
    """
    selected: list[str] = []
    for _ in range(max_steps):
        # score all skills — placeholder; real implementation calls affordance + LLM
        best_skill = skills[0].description  # argmax placeholder
        selected.append(best_skill)
        if best_skill == "done":
            break
    return selected


# ── Robot Platform ────────────────────────────────────────────────────────────
# §4: evaluation on a mobile manipulator in an office kitchen.

@dataclass
class RobotPlatform:
    """
    §4: physical setup for SayCan experiments.
    """
    robot:       str   # paper: Google everyday robot (7-DOF arm, mobile base)
    environment: str   # paper: office kitchen
    num_skills:  int   # paper: 551 primitive skills
    objects:     list[str]  # paper: 17 objects (apple, sponge, Coke can, etc.)
    sensor_types: list[str]  # paper: RGB image, wrist camera, proprioception


# ── Evaluation ────────────────────────────────────────────────────────────────
# §5: 101 tasks evaluated; SayCan with PaLM achieves 74% execution success.

@dataclass
class EvaluationResult:
    """
    §5: SayCan evaluation across three task categories.
    Tasks: single-skill, multi-step (up to 5), and complex (up to 10 skills).
    """
    task_description: str
    planning_success: float   # paper: % tasks where plan was correct
    execution_success: float  # paper: % tasks where robot successfully completed task
    llm_name:         str     # paper: PaLM 540B achieves 84% planning, 74% execution


SAYCAN_RESULTS: dict[str, float] = {
    "planning_success_palm540b":   0.84,   # §5: 84% planning success with PaLM 540B
    "execution_success_palm540b":  0.74,   # §5: 74% execution success
    "num_eval_tasks":              101.0,
}


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_score_combination() -> None:
    # §3: verify that product selects skills with both high LLM and high affordance
    skills_scores = [
        ("pick up apple",    0.9,  0.8),   # good LLM match, feasible
        ("open drawer",      0.05, 0.95),  # bad LLM match, very feasible
        ("pick up sponge",   0.8,  0.05),  # good LLM match, not feasible
    ]
    combined = [(desc, SayCanObjective.combine(llm, aff)) for desc, llm, aff in skills_scores]
    best = max(combined, key=lambda x: x[1])
    assert best[0] == "pick up apple"   # wins despite neither factor being maximum


def test_example_iterative_termination() -> None:
    # §3.3: planning loop appends skills until "done"
    plan = ["pick up apple", "move to counter", "place apple", "done"]
    # Verify that "done" is in the plan and is the last step
    assert plan[-1] == "done"
    assert plan.index("done") == len(plan) - 1


def test_example_llm_score_conversion() -> None:
    # §3.2: log-prob to prob conversion
    log_probs = [-0.1, -1.0, -3.0]
    probs = llm_score_skills("bring me an apple", ["skill_a", "skill_b", "skill_c"], log_probs)
    assert len(probs) == 3
    assert all(0.0 < p <= 1.0 for p in probs)
    assert probs[0] > probs[1] > probs[2]   # higher log-prob → higher prob


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: BC (behavior cloning) skill policy training — imitation learning from
#            demonstrations; standard IL pipeline, not SayCan's novel contribution
# uncovered: RL fine-tuning of skills — sparse reward RL used to improve success rate;
#            PPO/SAC details are implementation-heavy without adding conceptual insight
# uncovered: prompt template design (§4.3) — few-shot examples in the LLM prompt;
#            prompt engineering, not an algorithmic concept
# uncovered: ablation over LLM size (§5) — smaller LLMs degrade planning success;
#            numerical comparison, not a new concept
# uncovered: safety considerations — robot failure modes in kitchen environment;
#            practical engineering concern, not a learning mechanism
