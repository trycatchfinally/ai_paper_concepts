"""
Morris et al. (2023) — "Levels of AGI for Operationalizing Progress on the Path to AGI"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple


# ── Six Design Principles ─────────────────────────────────────────────────────
# Paper §3: any useful AGI definition should satisfy six criteria.

class AGIPrinciple(str, Enum):
    CAPABILITIES_NOT_PROCESSES   = "capabilities_not_processes"   # §3 Principle 1
    GENERALITY_AND_PERFORMANCE   = "generality_and_performance"   # §3 Principle 2
    COGNITIVE_NOT_PHYSICAL       = "cognitive_not_physical"       # §3 Principle 3
    POTENTIAL_NOT_DEPLOYMENT     = "potential_not_deployment"     # §3 Principle 4
    ECOLOGICAL_VALIDITY          = "ecological_validity"          # §3 Principle 5
    PATH_NOT_ENDPOINT            = "path_not_endpoint"            # §3 Principle 6


@dataclass
class PrincipleDefinition:
    """One of the six design principles with its rationale (paper §3)."""
    principle:  AGIPrinciple
    rationale:  str


def build_principles() -> list[PrincipleDefinition]:
    """Instantiate all six principles from paper §3."""
    return [
        PrincipleDefinition(
            AGIPrinciple.CAPABILITIES_NOT_PROCESSES,
            "AGI is defined by what it can do, not how it does it. "
            "Consciousness, sentience, human-like reasoning are process-oriented "
            "and not necessary prerequisites. (§3 P1)",
        ),
        PrincipleDefinition(
            AGIPrinciple.GENERALITY_AND_PERFORMANCE,
            "Both breadth (generality) and depth (performance) are required. "
            "A highly general but low-performing system is not AGI; "
            "a superhuman-narrow system is not AGI either. (§3 P2)",
        ),
        PrincipleDefinition(
            AGIPrinciple.COGNITIVE_NOT_PHYSICAL,
            "Robotic embodiment is not a prerequisite. Metacognitive capabilities "
            "(learning new tasks, knowing when to ask for help) are required. (§3 P3)",
        ),
        PrincipleDefinition(
            AGIPrinciple.POTENTIAL_NOT_DEPLOYMENT,
            "AGI status requires demonstrating capability, not actual deployment. "
            "Removes nontechnical hurdles (legal, ethical) from the definition. (§3 P4)",
        ),
        PrincipleDefinition(
            AGIPrinciple.ECOLOGICAL_VALIDITY,
            "Benchmark tasks must align with real-world tasks people value, "
            "not just easy-to-automate metrics. (§3 P5)",
        ),
        PrincipleDefinition(
            AGIPrinciple.PATH_NOT_ENDPOINT,
            "Levels of AGI (analogous to SAE driving automation levels) allow "
            "nuanced progress discussions and risk assessment at each stage. (§3 P6)",
        ),
    ]


# ── Two-Dimensional Taxonomy: Performance × Generality ───────────────────────
# Paper §4, Table 1: matrixed leveling system.
# Performance: depth — how well relative to human percentile on a given task.
# Generality: breadth — what fraction of cognitive tasks the system can do.

class PerformanceLevel(int, Enum):
    LEVEL_0   = 0   # No AI
    LEVEL_1   = 1   # Emerging: ≥ unskilled human
    LEVEL_2   = 2   # Competent: ≥ 50th percentile skilled adults
    LEVEL_3   = 3   # Expert: ≥ 90th percentile skilled adults
    LEVEL_4   = 4   # Exceptional: ≥ 99th percentile skilled adults
    LEVEL_5   = 5   # Superhuman: outperforms 100% of humans


class GeneralityLevel(str, Enum):
    NARROW  = "narrow"   # clearly scoped task or set of tasks
    GENERAL = "general"  # wide range of non-physical + metacognitive tasks


class AGILevel(NamedTuple):
    """
    One cell in the 5×2 AGI taxonomy matrix (paper §4 Table 1).
    Performance × Generality uniquely identifies a level.
    """
    performance: PerformanceLevel
    generality:  GeneralityLevel
    label:       str                # human-readable label (paper Table 1)
    examples:    list[str]          # example systems at this level (as of 2023)


def build_agi_matrix() -> list[AGILevel]:
    """Full AGI taxonomy matrix from paper §4 Table 1."""
    return [
        # Narrow column
        AGILevel(PerformanceLevel.LEVEL_0, GeneralityLevel.NARROW,  "No Narrow AI",
                 ["calculator software", "compiler"]),
        AGILevel(PerformanceLevel.LEVEL_1, GeneralityLevel.NARROW,  "Emerging Narrow AI",
                 ["GOFAI", "SHRDLU", "simple rule-based systems"]),
        AGILevel(PerformanceLevel.LEVEL_2, GeneralityLevel.NARROW,  "Competent Narrow AI",
                 ["Jigsaw toxicity detector", "Siri", "Alexa", "PaLI VQA", "Watson"]),
        AGILevel(PerformanceLevel.LEVEL_3, GeneralityLevel.NARROW,  "Expert Narrow AI",
                 ["Grammarly", "Imagen", "DALL-E 2"]),
        AGILevel(PerformanceLevel.LEVEL_4, GeneralityLevel.NARROW,  "Exceptional Narrow AI",
                 ["Deep Blue", "AlphaGo"]),
        AGILevel(PerformanceLevel.LEVEL_5, GeneralityLevel.NARROW,  "Superhuman Narrow AI",
                 ["AlphaFold", "AlphaZero", "Stockfish"]),
        # General column
        AGILevel(PerformanceLevel.LEVEL_0, GeneralityLevel.GENERAL, "No General AI",
                 ["human-in-the-loop computing", "Amazon Mechanical Turk"]),
        AGILevel(PerformanceLevel.LEVEL_1, GeneralityLevel.GENERAL, "Emerging AGI",
                 ["ChatGPT", "Bard", "Llama 2", "Gemini"]),
        AGILevel(PerformanceLevel.LEVEL_2, GeneralityLevel.GENERAL, "Competent AGI",
                 ["not yet achieved"]),
        AGILevel(PerformanceLevel.LEVEL_3, GeneralityLevel.GENERAL, "Expert AGI",
                 ["not yet achieved"]),
        AGILevel(PerformanceLevel.LEVEL_4, GeneralityLevel.GENERAL, "Exceptional AGI",
                 ["not yet achieved"]),
        AGILevel(PerformanceLevel.LEVEL_5, GeneralityLevel.GENERAL, "ASI (Artificial Superintelligence)",
                 ["not yet achieved"]),
    ]


def classify_system(
    performance: PerformanceLevel,
    generality:  GeneralityLevel,
    matrix:      list[AGILevel],
) -> AGILevel | None:
    """Look up the classification for a given performance × generality pair (§4)."""
    for level in matrix:
        if level.performance == performance and level.generality == generality:
            return level
    return None


# ── Performance Percentile Definitions ───────────────────────────────────────
# Paper §4: percentiles reference adults who possess the relevant skill.
# "Competent" on English writing is 50th percentile of literate English speakers,
# not 50th percentile of all humans.

@dataclass
class PerformanceThreshold:
    """
    Quantitative threshold for each performance level (paper §4).
    Percentile is relative to skilled adults in the relevant domain.
    """
    level:      PerformanceLevel
    descriptor: str
    percentile: str   # relative to skilled adult population


def performance_thresholds() -> list[PerformanceThreshold]:
    """Paper §4 performance level definitions."""
    return [
        PerformanceThreshold(PerformanceLevel.LEVEL_0, "No AI",         "N/A"),
        PerformanceThreshold(PerformanceLevel.LEVEL_1, "Emerging",       "≥ unskilled human"),
        PerformanceThreshold(PerformanceLevel.LEVEL_2, "Competent",      "≥ 50th percentile skilled"),
        PerformanceThreshold(PerformanceLevel.LEVEL_3, "Expert",         "≥ 90th percentile skilled"),
        PerformanceThreshold(PerformanceLevel.LEVEL_4, "Exceptional",    "≥ 99th percentile skilled"),
        PerformanceThreshold(PerformanceLevel.LEVEL_5, "Superhuman",     "outperforms 100% of humans"),
    ]


# ── Six Levels of Autonomy ────────────────────────────────────────────────────
# Paper §6.2, Table 2: human-AI interaction paradigms.
# Higher AGI capability unlocks higher autonomy; but higher autonomy ≠ required.
# Responsible deployment may use lower autonomy than capability allows.

class AutonomyLevel(int, Enum):
    LEVEL_0 = 0   # No AI: human does everything
    LEVEL_1 = 1   # AI as Tool: automates mundane sub-tasks
    LEVEL_2 = 2   # AI as Consultant: invoked by human for substantive role
    LEVEL_3 = 3   # AI as Collaborator: co-equal human-AI collaboration
    LEVEL_4 = 4   # AI as Expert: AI drives; human provides feedback
    LEVEL_5 = 5   # AI as Agent: fully autonomous long-horizon action


@dataclass
class AutonomyParadigm:
    """One row in the Levels of Autonomy table (paper §6.2 Table 2)."""
    level:           AutonomyLevel
    description:     str
    example_systems: list[str]
    unlocking_agi:   str        # minimum AGI level needed to enable this autonomy
    risk_introduced: str


def build_autonomy_levels() -> list[AutonomyParadigm]:
    """Paper §6.2 Table 2: six autonomy paradigms."""
    return [
        AutonomyParadigm(AutonomyLevel.LEVEL_0, "Human does everything",
                         ["pencil and paper", "text editor"],
                         "No AI", "status quo risks"),
        AutonomyParadigm(AutonomyLevel.LEVEL_1, "AI automates mundane sub-tasks",
                         ["search engine", "grammar checker", "translation app"],
                         "Possible: Emerging Narrow AI; Likely: Competent Narrow AI",
                         "de-skilling, over-reliance"),
        AutonomyParadigm(AutonomyLevel.LEVEL_2, "AI takes on substantive role when invoked",
                         ["LLM document summarizer", "code-generating assistant", "recommender"],
                         "Possible: Competent Narrow AI; Likely: Expert Narrow + Emerging AGI",
                         "over-trust, radicalization, targeted manipulation"),
        AutonomyParadigm(AutonomyLevel.LEVEL_3, "Co-equal human-AI collaboration",
                         ["chess training AI", "AI-generated social companions"],
                         "Possible: Emerging AGI; Likely: Expert Narrow + Competent AGI",
                         "anthropomorphization, parasocial relationships, rapid societal change"),
        AutonomyParadigm(AutonomyLevel.LEVEL_4, "AI drives; human provides feedback",
                         ["AlphaFold for protein structure", "AI-aided scientific discovery"],
                         "Possible: Exceptional Narrow AI; Likely: Expert AGI",
                         "mass labor displacement, decline of human exceptionalism"),
        AutonomyParadigm(AutonomyLevel.LEVEL_5, "Fully autonomous long-horizon action",
                         ["hypothetical future systems"],
                         "ASI or near-ASI",
                         "x-risk, misalignment, recursive self-improvement"),
    ]


# ── Risk × Level Interaction ──────────────────────────────────────────────────
# Paper §6.1: different AGI levels introduce qualitatively different risks.
# Expert AGI → structural risks (economic disruption, labor displacement).
# Exceptional / ASI → x-risks (deception, resource accumulation, self-improvement).

@dataclass
class LevelRiskProfile:
    """Risk categories associated with each AGI level (paper §6.1)."""
    agi_level:        str
    misuse_risk:      str   # unintentional or malicious misuse by humans
    alignment_risk:   str   # system pursuing misspecified goals
    structural_risk:  str   # societal-scale disruption


def risk_profiles() -> list[LevelRiskProfile]:
    """Paper §6.1: risk profiles by AGI level (abbreviated)."""
    return [
        LevelRiskProfile("Emerging / Competent AGI",
                         misuse_risk    = "incorrect task execution at scale",
                         alignment_risk = "low (limited capability)",
                         structural_risk = "misinformation, biased outputs"),
        LevelRiskProfile("Expert AGI",
                         misuse_risk    = "automated mis/disinformation at scale",
                         alignment_risk = "moderate (goal mis-specification affects more tasks)",
                         structural_risk = "widespread labor displacement, economic disruption"),
        LevelRiskProfile("Exceptional / ASI",
                         misuse_risk    = "catastrophic weaponization",
                         alignment_risk = "high (deceive, accumulate resources, recursive self-improve)",
                         structural_risk = "geopolitical destabilization, x-risk"),
    ]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_all_six_principles_covered() -> None:
    # Paper §3: six principles; all should be instantiated
    principles = build_principles()
    covered    = {p.principle for p in principles}
    assert covered == set(AGIPrinciple)


def test_example_classify_chatgpt_2023() -> None:
    # Paper §4: frontier LLMs ~= Emerging AGI (Level 1 General) as of 2023
    matrix = build_agi_matrix()
    result = classify_system(PerformanceLevel.LEVEL_1, GeneralityLevel.GENERAL, matrix)
    assert result is not None
    assert "Emerging AGI" in result.label
    assert any("ChatGPT" in ex or "Bard" in ex for ex in result.examples)


def test_example_alphafold_superhuman_narrow() -> None:
    # Paper §4: AlphaFold = Level 5 Narrow (Superhuman Narrow AI)
    matrix = build_agi_matrix()
    result = classify_system(PerformanceLevel.LEVEL_5, GeneralityLevel.NARROW, matrix)
    assert result is not None
    assert any("AlphaFold" in ex for ex in result.examples)


def test_example_autonomy_levels_ordered() -> None:
    # Higher autonomy level = more AI initiative = more risk
    paradigms = build_autonomy_levels()
    assert paradigms[0].level < paradigms[-1].level
    assert "x-risk" in paradigms[-1].risk_introduced.lower()


def test_example_competent_agi_not_yet_achieved() -> None:
    # Paper §4: Competent AGI (Level 2 General) not achieved as of 2023
    matrix = build_agi_matrix()
    competent_general = classify_system(PerformanceLevel.LEVEL_2, GeneralityLevel.GENERAL, matrix)
    assert competent_general is not None
    assert "not yet achieved" in competent_general.examples[0]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: benchmark design details (§5) — the paper explicitly does NOT propose a
#            benchmark; discusses properties an AGI benchmark should have instead
# uncovered: Anthropic RSP / AI Safety Levels (§6.1) — mentioned as concurrent work;
#            the risk taxonomy is covered by the risk profile dataclasses above
# uncovered: formal risk taxonomy with explicit mitigations — paper is a position paper;
#            detailed mitigation strategies are deferred to future work
# uncovered: metacognitive task specifications — paper discusses need for tasks like
#            "knowing when to ask for help" but does not define benchmark instances
# uncovered: nine AGI definition case studies (§2) — paper reviews Turing Test, Searle,
#            Gubrud, Legg, Shanahan, OpenAI, Marcus, Suleyman, Aguera y Arcas;
#            all nine are addressed in the six principles, not repeated separately
