"""
Mishra, Khashabi, Baral, Hajishirzi (2022) — "Cross-Task Generalization via Natural Language Crowdsourcing Instructions"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum

# ── Core distinction: instance-level vs. task-level generalization ─────────────

# Instance-level generalization (conventional NLP):
#   Train and test on the SAME task.
#   M(x) → y  for (x, y) from (X_train, Y_train); evaluate on (X_test, Y_test)

# Task-level generalization (this paper):
#   Train on SEEN tasks; evaluate on UNSEEN tasks using their natural language instruction.
#   M(I_t, x) → y  where t ∈ T_unseen, T_seen ∩ T_unseen = ∅
#   (§3, Table 1)

@dataclass
class Task:
    # paper: each task t has instructions I_t and input/output instances (§3)
    task_id:      str
    instruction:  "Instruction"
    instances:    list["TaskInstance"]   # (x, y) pairs for this task


@dataclass
class TaskInstance:
    input:  str   # x: input text for this task
    output: str   # y: target output text


@dataclass
class CrossTaskGeneralizationSetup:
    """
    Formal setup from §3.
    Train on T_seen tasks; evaluate ability to follow instructions for T_unseen tasks.
    No labeled instances from T_unseen are used during training.
    """
    seen_tasks:   list[Task]    # T_seen: tasks with training instances
    unseen_tasks: list[Task]    # T_unseen: tasks evaluated only via instructions

    @property
    def disjoint(self) -> bool:
        seen_ids   = {t.task_id for t in self.seen_tasks}
        unseen_ids = {t.task_id for t in self.unseen_tasks}
        return len(seen_ids & unseen_ids) == 0


# ── Natural Instructions dataset schema ───────────────────────────────────────

@dataclass
class Instruction:
    """
    Unified schema mapping crowdsourcing instructions to structured components.   (§4.2)
    Crowdsourcing instructions were originally written by NLP researchers to guide
    human annotators — they pre-date the instances, making them complete task definitions.
    This distinguishes Natural Instructions from retroactively-written prompt datasets.
    """
    definition:       str                    # main task description
    things_to_avoid:  list[str]              # constraints / negative constraints
    positive_examples: list["InstructionExample"]  # demonstrations of correct outputs
    negative_examples: list["InstructionExample"]  # demonstrations of wrong outputs with explanations


@dataclass
class InstructionExample:
    # paper: positive and negative examples in the instruction schema (§4.2)
    input:       str
    output:      str
    explanation: str = ""   # why this is correct/incorrect (in negative examples)


@dataclass
class NaturalInstructions:
    """
    The Natural Instructions (NATURAL INSTRUCTIONS) meta-dataset.   (§4)
    - 61 distinct NLP tasks
    - 193k task instances (input-output pairs)
    - Instructions obtained from crowdsourcing pipelines of existing NLP datasets
    Each task is a minimal, stand-alone subtask provided to crowdworkers.
    """
    n_tasks:     int = 61
    n_instances: int = 193_000
    tasks:       list[Task] = field(default_factory=list)


# ── Task categories ────────────────────────────────────────────────────────────

class TaskCategory(Enum):
    # major NLP task types represented in Natural Instructions   (§4.3)
    QUESTION_GENERATION    = "question_generation"
    ANSWER_GENERATION      = "answer_generation"
    CLASSIFICATION         = "classification"
    QUESTION_REWRITING     = "question_rewriting"
    TEXT_CATEGORIZATION    = "text_categorization"
    FILL_IN_BLANK          = "fill_in_blank"
    SENTENCE_COMPOSITION   = "sentence_composition"
    TITLE_GENERATION       = "title_generation"
    # ... paper covers various NLP sub-tasks as minimal crowdsourcing steps


# ── Cross-task model: M(I_t, x) → y ──────────────────────────────────────────

@dataclass
class CrossTaskModel:
    """
    Model that encodes both a task instruction I_t and an input x to produce y.
    Paper uses BART (a seq2seq LM) as the backbone.   (§5)

    Key design choice: instruction is prepended to the input before encoding.
    Training on T_seen teaches the model to *follow* instructions generically,
    enabling generalization to T_unseen at inference.
    """
    # backbone: seq2seq LM (BART in paper experiments)
    # training objective: cross-entropy on y given (I_t, x) for seen tasks

    def encode_prompt(self, instruction: Instruction, instance_input: str) -> str:
        """
        Concatenate instruction components with the instance input.
        Definition + positive/negative examples + test input.   (§5)
        """
        parts = [instruction.definition]
        for ex in instruction.positive_examples:
            parts.append(f"Positive example: input: {ex.input} output: {ex.output}")
        for ex in instruction.negative_examples:
            parts.append(f"Negative example: input: {ex.input} output: {ex.output}")
        parts.append(f"Now complete: {instance_input}")
        return "\n".join(parts)


# ── Generalization evaluation ──────────────────────────────────────────────────

@dataclass
class GeneralizationResult:
    """
    Paper evaluates cross-task generalization by measuring performance on T_unseen.
    Main result: model with instructions achieves 19% better cross-task generalization
    vs. model without instructions.   (§6)
    """
    with_instructions:    float   # accuracy/ROUGE on T_unseen with instruction access
    without_instructions: float   # same model, no instruction → must generalize without them

    @property
    def instruction_gain(self) -> float:
        return self.with_instructions - self.without_instructions


@dataclass
class ScalingWithSeenTasks:
    """
    Key finding: cross-task generalization improves with more seen tasks in training.
    Models with instructions show upward scaling; models without instructions plateau.   (§6, Fig. 2b)
    Implication: diversity of seen tasks matters, not just number of instances.
    """
    n_seen_tasks: list[int]              # |T_seen| varied in experiment
    with_instr_accuracy:    list[float]  # monotonically increasing
    without_instr_accuracy: list[float]  # roughly flat


# ── Instruction element ablation ──────────────────────────────────────────────

@dataclass
class InstructionAblation:
    """
    Measures contribution of each instruction component.   (§6.2)
    Definition is most important; examples (positive/negative) also help.
    Things-to-avoid provides additional signal for constrained tasks.
    """
    definition_only:         float   # accuracy using only the definition
    with_positive_examples:  float   # adds positive examples
    with_negative_examples:  float   # adds negative examples
    full_instruction:        float   # all components


# ── Upper bound estimation ─────────────────────────────────────────────────────

@dataclass
class PerformanceUpperBound:
    """
    Paper estimates an upper bound by training task-specific supervised models on T_unseen.
    Gap between cross-task model and upper bound is substantial — indicates significant
    headroom and motivates future work.   (§6.3)
    """
    cross_task_model_score:  float   # M(I_t, x) trained on T_seen
    task_specific_score:     float   # supervised model trained directly on T_unseen instances

    @property
    def gap(self) -> float:
        return self.task_specific_score - self.cross_task_model_score


# ── Comparison to contemporary work ───────────────────────────────────────────

@dataclass
class DataCollectionStrategy:
    """
    Key distinction between Natural Instructions and concurrent work (FLAN, PromptSource).  (§2)
    - Natural Instructions: instructions written *before* instances (by dataset creators)
      → complete task definitions with constraints, examples, things to avoid
    - Retroactive instructions: written *after* instances exist
      → may be incomplete or post-hoc rationalizations
    """
    name:             str
    pre_instance:     bool   # True if instructions were written before collecting instances
    includes_constraints: bool
    includes_negative_examples: bool


NATURAL_INSTRUCTIONS_STRATEGY = DataCollectionStrategy(
    name="Natural Instructions",
    pre_instance=True,
    includes_constraints=True,
    includes_negative_examples=True,
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_task_generalization_setup_disjoint() -> None:
    # Seen and unseen tasks must be disjoint
    t1 = Task("qa_1", Instruction("QA task", [], [], []), [])
    t2 = Task("cls_1", Instruction("Classification task", [], [], []), [])
    t3 = Task("gen_1", Instruction("Generation task", [], [], []), [])
    setup = CrossTaskGeneralizationSetup(seen_tasks=[t1, t2], unseen_tasks=[t3])
    assert setup.disjoint is True


def test_example_instruction_gain() -> None:
    # Paper main result: 19% gain from instructions (§6)
    result = GeneralizationResult(with_instructions=0.40, without_instructions=0.21)
    assert abs(result.instruction_gain - 0.19) < 1e-6


def test_example_encode_prompt_includes_definition() -> None:
    # Encoded prompt must contain the task definition
    model = CrossTaskModel()
    instr = Instruction(
        definition="Given a question, generate an answer.",
        things_to_avoid=["Do not repeat the question"],
        positive_examples=[InstructionExample("What is 2+2?", "4", "Simple arithmetic")],
        negative_examples=[InstructionExample("What is 2+2?", "2+2", "Restates the question")],
    )
    prompt = model.encode_prompt(instr, "What is the capital of France?")
    assert "Given a question" in prompt
    assert "capital of France" in prompt


def test_example_scaling_instruction_gain() -> None:
    # Instruction gain should hold at multiple scales of seen tasks
    sr = ScalingWithSeenTasks(
        n_seen_tasks=[10, 20, 30, 40, 50],
        with_instr_accuracy=[0.30, 0.35, 0.38, 0.41, 0.43],
        without_instr_accuracy=[0.25, 0.26, 0.26, 0.26, 0.27],
    )
    # with instructions: monotonically increasing
    assert all(
        sr.with_instr_accuracy[i] <= sr.with_instr_accuracy[i + 1]
        for i in range(len(sr.with_instr_accuracy) - 1)
    )


def test_example_performance_gap() -> None:
    # Gap between cross-task and supervised upper bound
    ub = PerformanceUpperBound(cross_task_model_score=0.40, task_specific_score=0.75)
    assert ub.gap > 0.30   # substantial headroom


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: BART seq2seq architecture and fine-tuning details — standard LM, not paper's contribution
# uncovered: ROUGE / exact-match evaluation metrics — standard NLP evaluation
# uncovered: crowdsourcing pipeline for dataset collection — data collection process
# uncovered: full 61-task taxonomy / task categories breakdown — empirical enumeration
# uncovered: comparison with PromptSource / FLAN experimental results — benchmark tables
