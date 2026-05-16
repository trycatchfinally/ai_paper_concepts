"""
Bommasani et al. (2021) — "On the Opportunities and Risks of Foundation Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Literal

# ── Foundation Model Definition ──────────────────────────────────────────────────

# paper §1: a "foundation model" is any model trained on broad data at scale
# that can be adapted to a wide range of downstream tasks.
# The name emphasizes the critically central yet *incomplete* character of these models —
# they are the foundation others build on, not complete end-to-end systems.

@dataclass
class FoundationModel:
    """Abstract characterization of a foundation model (§1, §4)."""
    name:              str
    training_modality: str    # e.g. "language", "vision", "multimodal"
    param_count:       int    # approximate parameter count
    training_data:     str    # brief description of training corpus
    # paper: scale causes emergent capabilities and incentivizes homogenization


# ── Two Defining Properties ──────────────────────────────────────────────────────

@dataclass
class Emergence:
    """Emergent capabilities: behaviors that arise unpredictably from scale (§4.1).

    The paper notes that foundation models' power comes partly from emergent properties:
    capabilities not directly trained for that appear once the model is large enough.
    Example: in-context few-shot learning in GPT-3 (Brown et al. 2020).
    """
    description: str
    observed_in:  list[str]  # model names where this emerged


@dataclass
class Homogenization:
    """Homogenization: a single foundation model underlies many downstream systems (§1).

    The paper warns that defects (biases, security vulnerabilities, failure modes)
    in the foundation model are *inherited* by all adapted downstream models.
    This is both a powerful leverage point and a systemic risk.
    """
    foundation_model:   str
    downstream_systems: list[str]  # adapted applications built on this model

    def risk_multiplier(self) -> int:
        """One flaw in the foundation propagates to all dependents."""
        return len(self.downstream_systems)


# ── Adaptation Paradigm ──────────────────────────────────────────────────────────

AdaptationMethod = Literal[
    "fine_tuning",        # update all weights on task-specific labeled data
    "prompt_tuning",      # learn soft prompt vectors; freeze model weights
    "in_context_learning", # few-shot demos in the context window; no gradient update
    "linear_probe",       # train a linear head on frozen representations
    "zero_shot",          # prompt the model with instructions; no task data
]

@dataclass
class AdaptationScenario:
    """How a foundation model is adapted to a downstream task (§4.2)."""
    method:       AdaptationMethod
    task:         str
    data_needed:  int  # labeled examples required; 0 for zero-shot


# ── Capability Dimensions ────────────────────────────────────────────────────────

# paper §4 organizes capabilities across modalities and task types

CapabilityDomain = Literal[
    "language",          # §4.1: NLU, NLG, translation, summarization
    "vision",            # §4.2: image classification, captioning, generation
    "code",              # §4.3: code generation, completion, explanation
    "reasoning",         # §4.4: arithmetic, logical, commonsense inference
    "robotics",          # §4.5: grounding language in physical action
    "human_interaction", # §4.6: dialogue, instruction following
]

@dataclass
class CapabilityAssessment:
    """Assessment of a foundation model's competence in one domain (§4)."""
    domain:       CapabilityDomain
    description:  str
    limitations:  list[str]


# ── Societal Risk Taxonomy ────────────────────────────────────────────────────────

# paper §5–§6: risks span technical and societal dimensions

RiskCategory = Literal[
    "misuse",             # deliberate harmful use (disinformation, cyberattacks)
    "inequity",           # unequal access, representation gaps, bias
    "environmental",      # carbon and energy cost of training
    "economic",           # labor displacement, concentration of power
    "legal",              # IP, privacy, liability questions
    "alignment",          # model behaves in ways that don't match human values
    "security",           # adversarial attacks, data poisoning
]

@dataclass
class RiskProfile:
    """Risk profile associated with deploying a foundation model (§5, §6)."""
    category:    RiskCategory
    description: str
    mitigation:  str  # proposed or existing mitigation approach


# ── Homogenization Risk Model ─────────────────────────────────────────────────────

@dataclass
class SystemicRisk:
    """Structural risk when a single foundation model underpins many systems (§1, §5.3).

    Because downstream models inherit the foundation's biases and failure modes,
    a flaw is not localized — it propagates across the entire ecosystem.
    The paper calls this a "leverage" with a dangerous flip side.
    """
    flaw_description:     str
    foundation_model:     str
    affected_downstream:  list[str]

    def affected_count(self) -> int:
        return len(self.affected_downstream)


# ── Research Agenda Items ─────────────────────────────────────────────────────────

# paper §7: the report identifies key open research questions

ResearchPriority = Literal[
    "interpretability",       # understand *why* models produce outputs
    "evaluation_methodology", # measuring emergent capabilities reliably
    "data_governance",        # provenance, consent, documentation for training data
    "access_policy",          # who can use foundation models and under what terms
    "benchmarking",           # standardized evaluation across domains
    "safety",                 # reducing misuse and alignment failures
]

@dataclass
class ResearchDirection:
    """One research direction flagged as critical by the report (§7)."""
    priority:    ResearchPriority
    description: str
    interdisciplinary: bool  # does it require non-CS expertise?


# ── Examples ─────────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_emergence_vs_homogenization() -> None:
    # emergence is a source of power; homogenization is a source of systemic risk (§1)
    em = Emergence(
        description="In-context few-shot learning without gradient updates",
        observed_in=["GPT-3", "PaLM", "Codex"],
    )
    hom = Homogenization(
        foundation_model="GPT-3",
        downstream_systems=["Codex", "ChatGPT", "various API products"],
    )
    assert len(em.observed_in) > 1
    # a flaw in GPT-3 affects all three downstream systems
    assert hom.risk_multiplier() == 3


def test_example_adaptation_spectrum() -> None:
    # methods vary from most data-hungry (fine-tuning) to least (zero-shot) (§4.2)
    ft = AdaptationScenario(method="fine_tuning",        task="sentiment", data_needed=10_000)
    zs = AdaptationScenario(method="zero_shot",          task="sentiment", data_needed=0)
    ic = AdaptationScenario(method="in_context_learning",task="sentiment", data_needed=5)
    assert ft.data_needed > ic.data_needed > zs.data_needed


def test_example_systemic_risk_propagation() -> None:
    # paper §5.3: a single foundation model flaw propagates to N downstream systems
    risk = SystemicRisk(
        flaw_description="Gender bias in pronoun prediction",
        foundation_model="BERT",
        affected_downstream=["Resume screener", "Translation API", "Chat assistant", "QA system"],
    )
    assert risk.affected_count() == 4  # one fix point, many failure points


def test_example_risk_categories() -> None:
    # the report covers both technical and sociotechnical risks (§5, §6)
    profiles: list[RiskProfile] = [
        RiskProfile("misuse",       "generation of disinformation at scale",    "access controls"),
        RiskProfile("environmental","large CO2 footprint of pretraining",        "efficient training"),
        RiskProfile("inequity",     "performance gaps across demographic groups","diverse training data"),
    ]
    categories = {p.category for p in profiles}
    assert "misuse" in categories and "environmental" in categories


def test_example_research_priorities() -> None:
    # report identifies interpretability and evaluation as critical gaps (§7)
    directions: list[ResearchDirection] = [
        ResearchDirection("interpretability",       "probing why models generalize",     interdisciplinary=False),
        ResearchDirection("data_governance",        "consent and provenance for corpora", interdisciplinary=True),
        ResearchDirection("evaluation_methodology", "measuring emergent capabilities",    interdisciplinary=False),
    ]
    interdisciplinary_count = sum(1 for d in directions if d.interdisciplinary)
    assert interdisciplinary_count >= 1


# ── Uncovered ─────────────────────────────────────────────────────────────────────
# uncovered: per-domain technical surveys (vision, robotics, code) — lengthy reviews; code doesn't compress them usefully
# uncovered: economic impact modeling — macroeconomic projections; not amenable to code
# uncovered: legal and ethical framework analysis (§6) — jurisprudence; requires domain expertise beyond CS
# uncovered: specific benchmark results — this is a position/survey paper, not primarily empirical
# uncovered: detailed model architecture comparisons — covered better by individual architecture papers (BERT, GPT-3, T5)
