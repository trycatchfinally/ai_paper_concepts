"""
Wang et al. (2023) — "Voyager: An Open-Ended Embodied Agent with Large Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np

# ── Agent state ────────────────────────────────────────────────────────────────

@dataclass
class MinecraftState:
    """
    paper: agent's current state fed into GPT-4 prompts for both curriculum and code generation (§2.1)
    All fields are text or numeric; serialized into natural language for the LM.
    """
    inventory:       list[str]   # items in hand
    equipment:       list[str]   # equipped gear
    nearby_blocks:   list[str]   # blocks within render distance
    nearby_entities: list[str]   # mobs, animals, etc.
    biome:           str         # e.g. "forest", "desert"
    time_of_day:     int         # 0–24000 Minecraft ticks
    health:          float       # 0–20
    hunger:          float       # 0–20
    position:        tuple[float, float, float]  # (x, y, z)


# ── Automatic Curriculum ───────────────────────────────────────────────────────

@dataclass
class CurriculumPrompt:
    """
    paper: input prompt to GPT-4 for task proposal; bottom-up, state-aware (§2.1, Fig. 3)
    Four components: directives, agent state, history, self-ask context.
    """
    directives:       str          # e.g. "discover as many diverse things as possible"
    agent_state:      MinecraftState
    completed_tasks:  list[str]    # paper: 'previously completed tasks' for frontier context
    failed_tasks:     list[str]    # paper: 'previously failed tasks'
    self_ask_context: str          # GPT-3.5-generated Q&A to enrich context (§2.1)


@dataclass
class ProposedTask:
    """paper: task returned by the automatic curriculum; difficulty calibrated to current state (§2.1)"""
    description: str
    rationale:   str   # why GPT-4 chose this task given current state


def propose_next_task(
    prompt: CurriculumPrompt,
) -> ProposedTask:
    """
    paper: curriculum calls GPT-4 to propose a task not too hard given current capabilities (§2.1)
    'novelty search' in-context: encourages diversity over already-completed items.
    """
    ...  # GPT-4 call stubbed
    return ProposedTask(description="mine wood", rationale="basic resource")


# ── Skill Library ──────────────────────────────────────────────────────────────

@dataclass
class Skill:
    """
    paper: each skill is an executable JavaScript function stored in the skill library (§2.2)
    Skills are temporally extended, interpretable, and compositional — they call other skills.
    """
    name:          str        # e.g. "craftStoneShovel"
    description:   str        # natural-language description used for embedding & retrieval
    code:          str        # executable JavaScript that uses Mineflayer control primitives
    embedding:     np.ndarray = field(default_factory=lambda: np.zeros(1536))
    # paper: embedding is of the description text (§2.2, Fig. 4)


@dataclass
class SkillLibrary:
    """
    paper: ever-growing vector database of skills; keys are description embeddings (§2.2)
    New skills added after successful self-verification; never deleted (lifelong accumulation).
    """
    skills: list[Skill] = field(default_factory=list)

    def add(self, skill: Skill) -> None:
        """paper: add verified skill to library (§2.2, Fig. 4 top)"""
        self.skills.append(skill)

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> list[Skill]:
        """
        paper: retrieve top-5 relevant skills by cosine similarity to query embedding (§2.2, Fig. 4 bottom)
        Query = embedding of task plan + environment feedback summary.
        """
        if not self.skills:
            return []
        embeddings = np.stack([s.embedding for s in self.skills])
        scores = embeddings @ query_embedding / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-9
        )
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.skills[i] for i in top_indices]


# ── Iterative Prompting Mechanism ──────────────────────────────────────────────

class FeedbackType(Enum):
    """
    paper: three types of feedback used to refine generated code (§2.3)
    All are text strings injected into the next GPT-4 code-generation prompt.
    """
    ENVIRONMENT = "environment"   # bot.chat() messages about intermediate progress
    EXECUTION   = "execution"     # interpreter errors — syntax / invalid operations
    SELF_VERIFY = "self_verify"   # GPT-4 critic success/failure verdict + critique


@dataclass
class FeedbackMessage:
    """One round of feedback from the environment, interpreter, or critic."""
    kind:    FeedbackType
    content: str   # natural-language text injected into next prompt


@dataclass
class CodeGenerationPrompt:
    """
    paper: input to GPT-4 for skill code synthesis; five components (§2.2)
    """
    guidelines:         str          # "make it generic and reusable"
    primitive_apis:     list[str]    # Mineflayer control primitives available
    retrieved_skills:   list[Skill]  # top-5 from SkillLibrary.retrieve()
    previous_code:      Optional[str]
    feedback:           list[FeedbackMessage]
    agent_state:        MinecraftState
    chain_of_thought:   str          # paper: CoT reasoning before code generation (§2.2)


@dataclass
class IterativeRefinementLoop:
    """
    paper: repeat up to max_rounds; if self-verification passes, commit skill to library (§2.3)
    If stuck after 4 rounds, ask curriculum for a different task.
    """
    max_rounds:      int = 4          # paper: 4 rounds before giving up on a task
    current_round:   int = 0
    task_succeeded:  bool = False

    def should_continue(self) -> bool:
        return not self.task_succeeded and self.current_round < self.max_rounds


# ── Self-Verification ──────────────────────────────────────────────────────────

@dataclass
class SelfVerificationResult:
    """
    paper: a separate GPT-4 agent acts as critic — checks success and suggests fixes (§2.3)
    More comprehensive than self-reflection: explicitly checks success AND reflects on failures.
    """
    success:   bool
    critique:  str   # if not success: suggestion on how to complete the task


def self_verify(
    task:        ProposedTask,
    agent_state: MinecraftState,
) -> SelfVerificationResult:
    """
    paper: 'instantiate another GPT-4 agent for self-verification' (§2.3)
    Stubbed — actual call uses blackbox GPT-4 query.
    """
    ...
    return SelfVerificationResult(success=False, critique="need 2 more planks before crafting")


# ── Full agent loop (sketch) ───────────────────────────────────────────────────

@dataclass
class VoyagerAgent:
    """
    paper: Voyager's three-module architecture — curriculum + skill library + iterative prompting (§2)
    Interacts with GPT-4 through blackbox queries; no gradient-based finetuning needed.
    """
    skill_library:        SkillLibrary
    refinement_loop:      IterativeRefinementLoop
    completed_tasks:      list[str]  = field(default_factory=list)
    failed_tasks:         list[str]  = field(default_factory=list)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_skill_library_retrieval() -> None:
    # illustrates: skill retrieval by cosine similarity of description embeddings
    lib = SkillLibrary()
    skill_a = Skill(
        name="mineWood", description="mine oak wood from a tree",
        code="bot.dig(targetBlock)", embedding=np.array([1.0, 0.0, 0.0]),
    )
    skill_b = Skill(
        name="combatZombie", description="fight zombie with sword",
        code="bot.attack(entity)", embedding=np.array([0.0, 1.0, 0.0]),
    )
    lib.add(skill_a)
    lib.add(skill_b)
    query = np.array([0.9, 0.1, 0.0])   # close to "mine wood"
    results = lib.retrieve(query, top_k=1)
    assert results[0].name == "mineWood"


def test_example_iterative_refinement() -> None:
    # illustrates: loop continues until success or max_rounds hit
    loop = IterativeRefinementLoop(max_rounds=4)
    rounds = 0
    while loop.should_continue():
        loop.current_round += 1
        rounds += 1
        if rounds == 2:
            loop.task_succeeded = True
    assert loop.task_succeeded
    assert loop.current_round == 2


def test_example_skill_composition() -> None:
    # illustrates: complex skills call simpler ones — no catastrophic forgetting
    simple = Skill(
        name="mineWood", description="mine oak wood",
        code="await mineBlock(bot, 'oak_log', 1);",
    )
    complex_skill = Skill(
        name="craftWoodenPickaxe", description="craft a wooden pickaxe",
        code=(
            "await mineWood(bot);\n"
            "await craftItem(bot, 'wooden_pickaxe', 1);"
        ),
    )
    # composition: craftWoodenPickaxe depends on mineWood
    assert "mineWood" in complex_skill.code


def test_example_self_verification_gives_critique() -> None:
    # illustrates: on failure, critic gives specific corrective feedback
    state = MinecraftState(
        inventory=["2 planks"], equipment=[], nearby_blocks=["crafting_table"],
        nearby_entities=[], biome="forest", time_of_day=6000, health=20, hunger=20,
        position=(0.0, 64.0, 0.0),
    )
    task = ProposedTask(description="craft sticks", rationale="needed for tools")
    result = self_verify(task, state)
    # stubbed returns False + a critique — real call would use GPT-4
    assert isinstance(result.critique, str)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: MineDojo / Mineflayer control primitive APIs — environment-specific scaffolding
# uncovered: GPT-3.5 self-ask for additional context in curriculum prompt — cost-saving detail (§2.1)
# uncovered: tech tree milestone definitions (wooden axe → iron pickaxe → diamond) — eval setup
# uncovered: comparison baselines (ReAct, Reflexion, AutoGPT) — experiment section, no new structure
# uncovered: JavaScript code generation details — language-specific, not the core framework concept
