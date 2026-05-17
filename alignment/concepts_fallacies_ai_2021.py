"""
Mitchell (2021) — "Why AI is Harder Than We Think"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

import numpy as np

# ── AI Spring / Winter cycle ───────────────────────────────────────────────────

class Era(Enum):
    SPRING = auto()   # optimism, high investment, bold predictions
    WINTER = auto()   # disappointment, funding cuts, rebranding

@dataclass
class AIEpoch:
    """One node in the recurring boom-bust cycle described in §Springs and Winters."""
    era:        Era
    start_year: int
    trigger:    str   # what caused the shift (new technique, failed promise, etc.)
    prediction: str   # representative overconfident claim made during this spring

HISTORICAL_EPOCHS: list[AIEpoch] = [
    AIEpoch(Era.SPRING, 1956, "Dartmouth workshop; symbolic AI",
            "Machines will do any work a man can do within twenty years (Simon, 1960)"),
    AIEpoch(Era.WINTER, 1974, "Lighthill report; perceptron limits (Minsky & Papert 1969)", ""),
    AIEpoch(Era.SPRING, 1980, "Expert systems; Fifth Generation project; connectionism revival",
            "AI systems will be commercially deployed at scale by the late 1980s"),
    AIEpoch(Era.WINTER, 1987, "Expert-system brittleness; Fifth Gen failures", ""),
    AIEpoch(Era.SPRING, 2010, "Deep learning on ImageNet; transformer era",
            "Full self-driving by 2020 (Musk, 2019); human-level AI by 2040 (survey median)"),
]

# ── Fallacy 1 — First-Step Fallacy ────────────────────────────────────────────
# paper §Fallacy 1: Narrow intelligence is on a continuum with general intelligence

@dataclass
class CapabilityDemo:
    """A narrow AI achievement used (fallaciously) as evidence of general-AI progress."""
    system:          str    # e.g. "Deep Blue", "GPT-3", "AlphaGo"
    claimed_step:    str    # how it was described in press / by creators
    actual_scope:    str    # what the system actually does

def continuum_assumed(demo: CapabilityDemo) -> bool:
    """
    Returns True when a demo is presented as incremental progress toward general AI —
    Dreyfus's 'first-step fallacy': any improvement counts as progress along a single
    continuum, like a tree-climbing monkey counting as moon-landing progress (§Fallacy 1).
    """
    # In practice this is a rhetorical/sociological claim, not a computable one.
    # The function exists to name the concept; runtime result is illustrative only.
    return "step toward general intelligence" in demo.claimed_step.lower()

FIRST_STEP_EXAMPLES: list[CapabilityDemo] = [
    CapabilityDemo("Deep Blue",   "first step of an AI revolution",            "minimax tree search in chess"),
    CapabilityDemo("IBM Watson",  "first step into cognitive systems",          "IR + statistical QA on Jeopardy corpus"),
    CapabilityDemo("GPT-3",       "step toward general intelligence",           "next-token prediction on web text"),
]

# ── Fallacy 2 — Moravec's Paradox ─────────────────────────────────────────────
# paper §Fallacy 2: Easy things are easy and hard things are hard

class TaskDifficulty(NamedTuple):
    task:         str
    hard_for_ai:  bool   # True = surprisingly hard for machines
    hard_for_human: bool # True = requires deliberate effort for humans

# Moravec's paradox: the difficulty ordering is inverted between humans and machines.
# "Encoded in the large, highly evolved sensory and motor portions of the human brain
#  is a billion years of experience." (Moravec, quoted §Fallacy 2)
MORAVEC_EXAMPLES: list[TaskDifficulty] = [
    TaskDifficulty("walk down a crowded sidewalk",   hard_for_ai=True,  hard_for_human=False),
    TaskDifficulty("recognize your mother's face",   hard_for_ai=True,  hard_for_human=False),
    TaskDifficulty("solve complex math problems",    hard_for_ai=False, hard_for_human=True),
    TaskDifficulty("play chess at grandmaster level",hard_for_ai=False, hard_for_human=True),
    TaskDifficulty("play charades",                  hard_for_ai=True,  hard_for_human=False),
    TaskDifficulty("translate 100 language pairs",   hard_for_ai=False, hard_for_human=True),
]

def moravec_inverted(task: TaskDifficulty) -> bool:
    """True when the task exhibits Moravec inversion: easy for humans, hard for AI."""
    return task.hard_for_ai and not task.hard_for_human

# Simon's error (§Fallacy 2): "Everything of interest in cognition happens above
# the 100ms level." Ng echoed this in 2016: automate any task doable in <1 second.
# Both assume unconscious perception is computationally cheap — Moravec's paradox refutes this.
SIMON_THRESHOLD_MS: int = 100   # paper: "100-millisecond level"

# ── Fallacy 3 — Wishful Mnemonics ─────────────────────────────────────────────
# paper §Fallacy 3: The lure of wishful mnemonics

@dataclass
class WishfulMnemonic:
    """
    McDermott (1976): using human-intelligence words as program/benchmark names
    'begs the question' and misleads researchers and the public (§Fallacy 3).
    The antidote: rename the loop 'G0034' and ask if G0034 implements understanding.
    """
    term_used:      str   # the anthropomorphic label (e.g. "understands", "reads")
    actual_process: str   # what the system actually computes
    who_used_it:    str   # source of the claim

MNEMONIC_EXAMPLES: list[WishfulMnemonic] = [
    WishfulMnemonic("reads all health-care texts",   "BM25/TF-IDF retrieval over indexed corpus",       "IBM executive on Watson"),
    WishfulMnemonic("understands context in 7 langs","cross-lingual embedding similarity",               "IBM Watson website"),
    WishfulMnemonic("thought it would win",          "softmax win-probability output head",              "DeepMind on AlphaGo"),
    WishfulMnemonic("goal is to beat best humans",   "maximize expected score under learned value fn",   "Demis Hassabis on AlphaGo"),
]

# Benchmark wishful mnemonics: the benchmark names claim to measure general abilities
# (reading comprehension, natural-language understanding) but test only narrow proxies
# vulnerable to shortcut learning (§Fallacy 3).
@dataclass
class BenchmarkMnemonic:
    name:           str
    claimed_ability: str
    actual_test:    str
    machines_beat_humans: bool   # True = machines surpassed humans on *this* proxy

BENCHMARK_MNEMONICS: list[BenchmarkMnemonic] = [
    BenchmarkMnemonic("SQuAD",  "question answering",            "span extraction from Wikipedia passages",    True),
    BenchmarkMnemonic("RACE",   "reading comprehension",         "MC over Chinese high-school exam passages",  True),
    BenchmarkMnemonic("GLUE",   "natural-language understanding", "aggregate of 9 classification tasks",       True),
]

# ── Fallacy 4 — Intelligence is All in the Brain ──────────────────────────────
# paper §Fallacy 4: Intelligence is all in the brain

class CognitionModel(Enum):
    DISEMBODIED = auto()   # PSSH / information-processing model: body is just I/O
    EMBODIED    = auto()   # Johnson, Fincher-Kiefer: thought is grounded in body/perception

@dataclass
class AIParadigm:
    """Maps an AI research tradition to its implicit cognition model."""
    name:            str
    era:             str
    cognition_model: CognitionModel
    body_role:       str   # how (or whether) the body enters the picture

AI_PARADIGMS: list[AIParadigm] = [
    AIParadigm("Symbolic AI / PSSH",      "1956–1980s", CognitionModel.DISEMBODIED,
               "body irrelevant; symbols manipulated in a physical symbol system (Newell & Simon 1976)"),
    AIParadigm("Expert Systems",          "1980s",      CognitionModel.DISEMBODIED,
               "handcrafted rules; tacit/embodied knowledge of human experts not captured"),
    AIParadigm("Connectionism / DNN",     "1986–now",   CognitionModel.DISEMBODIED,
               "brain-in-a-vat: passively ingests data, outputs behavior; no active embodiment"),
    AIParadigm("Embodied AI / Dev. Robots","1990s–now", CognitionModel.EMBODIED,
               "intelligence arises from sensorimotor loops with the world"),
]

# Orthogonality thesis (Bostrom §Fallacy 4): intelligence and goals are independent,
# so any intelligence level can be paired with any terminal goal (e.g., paperclip maximizer).
# Mitchell's rebuttal: psychology/neuroscience give no evidence that "pure rationality"
# is separable from emotions, embodiment, and cultural shaping that co-constitute cognition.
@dataclass
class OrthogonalityThesis:
    """Bostrom / Russell claim: intelligence ⊥ goals (§Fallacy 4)."""
    intelligence_level: float   # arbitrary scale
    terminal_goal:      str     # any goal can be plugged in, e.g. "maximize paperclips"

    def mitchell_rebuttal(self) -> str:
        return (
            "No empirical support in psychology or neuroscience for 'pure rationality' "
            "separable from emotions, embodied biases, and social context."
        )

# ── Shortcut Learning ──────────────────────────────────────────────────────────
# Cross-cutting theme connecting Fallacy 1 (narrow ≠ general) and Fallacy 3 (benchmarks)

def shortcut_accuracy(
    train_spurious: np.ndarray,   # spurious feature correlated with label in training set
    train_labels:   np.ndarray,   # ground-truth labels
    test_spurious:  np.ndarray,   # same spurious feature in test set (may differ)
    test_labels:    np.ndarray,
) -> tuple[float, float]:
    """
    Illustrates the shortcut-learning failure mode (§Introduction, §Fallacy 3).
    A model that learned the spurious correlation achieves high train accuracy
    but degrades on a test distribution where the correlation doesn't hold.

    This is a stub: a real model (e.g., logistic regression on the spurious feature)
    would be needed for a non-trivial result.
    """
    # Trivial "model": predict label from spurious feature directly
    train_preds = (train_spurious > 0.5).astype(int)
    test_preds  = (test_spurious  > 0.5).astype(int)
    train_acc = float(np.mean(train_preds == train_labels))
    test_acc  = float(np.mean(test_preds  == test_labels))
    return train_acc, test_acc

# ── Common Sense ───────────────────────────────────────────────────────────────
# §Conclusions: the "dark matter of AI" — what's missing across all four fallacies

@dataclass
class CommonSenseComponent:
    """Spelke & Kinzler (2007) 'core knowledge' domains cited in §Conclusions."""
    domain:      str   # space, time, causality, agents, objects
    innate:      bool  # present in human infants without explicit learning
    in_llms:     str   # rough assessment as of Mitchell 2021

CORE_KNOWLEDGE: list[CommonSenseComponent] = [
    CommonSenseComponent("space",      innate=True, in_llms="partial (geometric analogies)"),
    CommonSenseComponent("time",       innate=True, in_llms="partial (ordering in text)"),
    CommonSenseComponent("causality",  innate=True, in_llms="weak; confounded by correlation"),
    CommonSenseComponent("objects",    innate=True, in_llms="weak; no persistent object identity"),
    CommonSenseComponent("agents",     innate=True, in_llms="weak; no theory of mind"),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_first_step_fallacy() -> None:
    # Narrow task success does not imply progress on general intelligence.
    for demo in FIRST_STEP_EXAMPLES:
        # Each demo was presented as a step toward general AI …
        assert len(demo.claimed_step) > 0
        # … but its actual scope is strictly narrower.
        assert demo.actual_scope != demo.claimed_step

def test_example_moravec_paradox() -> None:
    # At least half the MORAVEC_EXAMPLES show inversion.
    inverted = [t for t in MORAVEC_EXAMPLES if moravec_inverted(t)]
    assert len(inverted) >= len(MORAVEC_EXAMPLES) // 2

def test_example_wishful_mnemonics() -> None:
    # Every mnemonic in the list has a more mundane description of what really happens.
    for wm in MNEMONIC_EXAMPLES:
        assert wm.actual_process != wm.term_used
        assert len(wm.actual_process) > 0

def test_example_benchmark_mnemonic() -> None:
    # All three canonical benchmarks have machines beating humans on the proxy task.
    beating = [b for b in BENCHMARK_MNEMONICS if b.machines_beat_humans]
    assert len(beating) == 3

def test_example_orthogonality_thesis() -> None:
    # Mitchell's rebuttal is a non-empty string.
    thesis = OrthogonalityThesis(intelligence_level=1e6, terminal_goal="maximize paperclips")
    rebuttal = thesis.mitchell_rebuttal()
    assert "neuroscience" in rebuttal

def test_example_disembodied_paradigms() -> None:
    # Dominant AI paradigms (symbolic + DNN) are disembodied; embodied AI is minority.
    disembodied = [p for p in AI_PARADIGMS if p.cognition_model == CognitionModel.DISEMBODIED]
    embodied    = [p for p in AI_PARADIGMS if p.cognition_model == CognitionModel.EMBODIED]
    assert len(disembodied) > len(embodied)

def test_example_shortcut_learning() -> None:
    # When spurious feature aligns with labels in train but not test, accuracy drops.
    rng = np.random.default_rng(42)
    n   = 200
    # Training: spurious feature = label (perfect correlation)
    labels_train   = rng.integers(0, 2, n)
    spurious_train = labels_train.astype(float)
    # Test: spurious feature is random noise
    labels_test    = rng.integers(0, 2, n)
    spurious_test  = rng.random(n)

    train_acc, test_acc = shortcut_accuracy(spurious_train, labels_train,
                                            spurious_test,  labels_test)
    assert train_acc > 0.95         # shortcut works perfectly on training data
    assert test_acc  < train_acc    # degrades on distribution shift

def test_example_core_knowledge_gaps() -> None:
    # At least some core-knowledge domains are weak in LLMs (as of 2021).
    weak = [c for c in CORE_KNOWLEDGE if "weak" in c.in_llms]
    assert len(weak) >= 2

def test_example_ai_cycle() -> None:
    # Historical epochs alternate Spring / Winter.
    eras = [e.era for e in HISTORICAL_EPOCHS]
    for i in range(len(eras) - 1):
        assert eras[i] != eras[i + 1], "consecutive epochs should alternate"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: transfer learning subfield — paper names it but doesn't define algorithms; no code adds insight
# uncovered: adversarial perturbations (§Introduction) — well-modeled elsewhere; stub would be redundant
# uncovered: Physical Symbol System Hypothesis formal statement — philosophical claim, not an algorithm
# uncovered: full AI springs/winters timeline detail — historical narrative; table form is sufficient
# uncovered: embodied cognition neuroscience evidence (Tucker, Barsalou) — empirical findings, not formalizable
# uncovered: Turing's child-machine proposal (§Conclusions) — one-sentence reference; no structure to model
