"""
Dafoe, Hughes et al. (2020) — "Open Problems in Cooperative AI"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


# ── Cooperative AI as a Distinct Research Program ────────────────────────────
# §1 Introduction: Cooperative AI ≠ multi-agent systems ∪ game theory ∪ alignment.
# It is a focused research conversation on COOPERATION PROBLEMS specifically.
# Distinct scope: agents seeking ways to jointly improve welfare.
# "Not the union of these existing areas, but rather an independent bet about
# the productivity of specific kinds of conversations." (Abstract)

@dataclass(frozen=True)
class CooperativeAIScope:
    """§Introduction: what Cooperative AI is and is not."""
    definition:           str = "AI research to study and help solve problems of cooperation"
    not_alignment:        str = "alignment is broader; cooperative AI is narrower and problem-defined"
    not_multiagent_union: str = "marl + game theory + HCI + NLP, but focused on cooperation"
    website:              str = "cooperativeAI.com"


# ── Dimensions of Cooperative Opportunities ──────────────────────────────────
# §Cooperative Opportunities: four axes along which cooperation problems vary.

class StrategicContext(str, Enum):
    PURE_COMMON   = "pure common interest"       # prisoners freed together or not
    MIXED_MOTIVES = "mixed motives"              # some conflicting, some aligned
    PURE_CONFLICT = "pure conflict"              # zero-sum (outside cooperative AI scope)


class EntityType(str, Enum):
    HUMAN_HUMAN   = "human-human"
    HUMAN_MACHINE = "human-machine"
    MACHINE_MACHINE = "machine-machine"


class PerspectiveType(str, Enum):
    INDIVIDUAL    = "individual"    # what should agent i do?
    SOCIAL_PLANNER = "social_planner"  # what policy maximizes group welfare?


@dataclass(frozen=True)
class CooperativeOpportunity:
    """§Cooperative Opportunities: characterize any cooperation problem."""
    strategic_context:    StrategicContext
    entity_type:          EntityType
    perspective:          PerspectiveType
    has_common_interest:  bool    # degree of aligned vs. conflicting interest
    has_conflict:         bool    # mixed-motive when both True


# ── Four Core Cooperative Capabilities ───────────────────────────────────────
# §Cooperative Capabilities: the bulk of the paper. Four capability categories.
# Each is an open problem area with sub-questions.

class CooperativeCapability(str, Enum):
    UNDERSTANDING  = "understanding"    # model other agents' beliefs, goals, capabilities
    COMMUNICATION  = "communication"    # share info; build common language; overcome mistrust
    COMMITMENT     = "commitment"       # credible promises; contracts; enforcement
    INSTITUTIONS   = "institutions"     # social structures that scaffold cooperation


# ── Understanding ─────────────────────────────────────────────────────────────
# §Understanding: agents must model other agents (Theory of Mind, beliefs, incentives).
# Self-driving car example: model whether pedestrian is aware of the car.
# Sub-capabilities:
#   - Modeling goals / beliefs / capabilities of others
#   - Understanding local conventions (which side of road to drive)
#   - Inferring intentions from behavior

@dataclass
class UnderstandingCapabilities:
    """§Understanding: what it means for an agent to understand others."""
    goal_modeling:      str = "infer what other agents are trying to achieve"
    belief_modeling:    str = "infer what other agents believe about the world"
    capability_modeling: str = "infer what other agents can and cannot do"
    convention_learning: str = "learn shared local norms (drive on right, yield rules)"
    intention_inference: str = "distinguish accident from purposeful action"
    # Theory of Mind underlies all of these


# ── Communication ─────────────────────────────────────────────────────────────
# §Communication: sharing information to coordinate.
# Challenges: building shared language without pre-specified meanings,
# overcoming mistrust and potential deception.
# Self-driving car: understanding police officer wave; expressing intent to other vehicles.

@dataclass
class CommunicationCapabilities:
    """§Communication: aspects of cooperative communication."""
    grounding_language:   str = "establish shared meaning for signals"
    deception_resistance: str = "avoid being misled; detect dishonest agents"
    trust_building:       str = "overcome initial mistrust through signaling"
    scalable_protocols:   str = "communication that works across many agents"


# ── Commitment ────────────────────────────────────────────────────────────────
# §Commitment: credible promises that prevent defection.
# Classic game theory problem: agents may benefit from reneging on agreements.
# Self-driving car: car A wants to cross lanes; car B yields only if A commits to leaving.
# Requires some mechanism for enforceable or verifiable commitments.

@dataclass
class CommitmentMechanism:
    """§Commitment: types of commitment mechanisms."""
    kind:        str
    description: str
    enforces:    bool   # whether defection is made impossible or just costly


COMMITMENT_EXAMPLES: list[CommitmentMechanism] = [
    CommitmentMechanism("contract",        "legally binding agreement",          enforces=True),
    CommitmentMechanism("stake",           "deposit forfeited on defection",     enforces=True),
    CommitmentMechanism("reputation",      "future cooperation contingent on past", enforces=False),
    CommitmentMechanism("trusted hardware","cryptographic commitment device",    enforces=True),
]


# ── Institutions ──────────────────────────────────────────────────────────────
# §Institutions: social structures that make cooperation easier.
# Decentralized: norms, conventions, culture
# Centralized: legal systems, formal rules, markets
# AI opportunities: design better mechanisms, verify compliance, model consequences.

class InstitutionType(str, Enum):
    NORM        = "norm"        # informal, decentralized (traffic conventions)
    MARKET      = "market"      # price mechanisms coordinating distributed choices
    LEGAL       = "legal"       # formal, centralized enforcement
    PLATFORM    = "platform"    # digital social coordination tool


@dataclass
class Institution:
    type:        InstitutionType
    description: str
    ai_role:     str    # how AI research contributes


# ── Downsides of Cooperative AI ───────────────────────────────────────────────
# §Downsides: research must anticipate ways cooperative capabilities can be misused.
# Key risks enumerated:
#   - Exclusion: some agents cooperate to exclude others
#   - Coercion: cooperative capabilities related to coercive capabilities
#   - Weaponization: cooperation against third parties

class CooperativeDownside(str, Enum):
    EXCLUSION    = "exclusion"    # in-group cooperation harms out-group
    COERCION     = "coercion"     # leverage over others via coordination power
    WEAPONIZATION = "weaponization"  # coalition for harmful ends


# ── Vignettes: Self-Driving Vehicles and COVID-19 ────────────────────────────
# §Why Cooperative AI: two grounding examples showing real-world stakes.

@dataclass
class CooperationVignette:
    """§Why Cooperative AI: motivating real-world cooperation problem."""
    domain:        str
    agents:        list[str]           # who needs to cooperate
    understanding: list[str]           # what each agent must model
    communication: list[str]           # what must be communicated
    commitment:    list[str]           # credible commitments required
    institutions:  list[str]           # structural support needed


SELF_DRIVING_VIGNETTE = CooperationVignette(
    domain="self-driving vehicles",
    agents=["AI driver", "human drivers", "pedestrians", "other AI drivers"],
    understanding=[
        "is pedestrian aware of car?",
        "what is other driver's intention when crossing lanes?",
        "are local driving conventions understood?",
    ],
    communication=[
        "understand police officer wave",
        "express intent to yield parking space without defection",
        "convoy coordination between different brand AI drivers",
    ],
    commitment=[
        "car B yields only if car A commits to leaving lane",
        "drivers commit to not taking parking spot while another waits",
    ],
    institutions=[
        "congestion pricing mechanisms",
        "joint policies for Pareto-improving traffic flow",
        "navigation app as mechanism for incentive-compatible routing",
    ],
)

COVID_VIGNETTE = CooperationVignette(
    domain="pandemic preparedness",
    agents=["national governments", "WHO", "pharmaceutical companies", "citizens"],
    understanding=["fair distribution of investment across unequal capacities"],
    communication=["disease outbreak reporting despite political pressure"],
    commitment=["nations commit to supply sharing despite crisis pressure"],
    institutions=["coordinating institutions for pandemic response"],
)


# ── Research Agenda Structure ─────────────────────────────────────────────────
# The paper proposes organizing AI research explicitly around cooperative problems.
# Key recommendation: construct unified theory and vocabulary, then bridge to
# adjacent sciences (political science, economics, sociology, psychology, neuroscience).

@dataclass
class ResearchAgenda:
    """§Conclusion: what the Cooperative AI research program should do."""
    build_training_environments: str = "tasks where cooperative capabilities are learnable and measurable"
    mixed_motives_research:      str = "complement pure common-interest work with trust/deception/commitment scenarios"
    human_norms_integration:     str = "machines must understand human ethics for cooperative arrangements"
    interdisciplinary_bridges:   str = "connect to political science, law, economics, sociology, psychology"
    downside_anticipation:       str = "study exclusion and coercion risks alongside cooperative capabilities"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cooperation_opportunity_taxonomy() -> None:
    # §Cooperative Opportunities: classify a cooperation problem
    highway_merging = CooperativeOpportunity(
        strategic_context=StrategicContext.MIXED_MOTIVES,
        entity_type=EntityType.HUMAN_MACHINE,
        perspective=PerspectiveType.INDIVIDUAL,
        has_common_interest=True,   # both prefer avoiding collision
        has_conflict=True,          # both prefer getting ahead first
    )
    _ = highway_merging

def test_example_four_capabilities() -> None:
    # §Cooperative Capabilities: all four are open problems
    capabilities = [c for c in CooperativeCapability]
    assert len(capabilities) == 4
    assert CooperativeCapability.UNDERSTANDING in capabilities
    assert CooperativeCapability.INSTITUTIONS in capabilities

def test_example_commitment_types() -> None:
    # §Commitment: credible vs. soft mechanisms
    hard = [m for m in COMMITMENT_EXAMPLES if m.enforces]
    soft = [m for m in COMMITMENT_EXAMPLES if not m.enforces]
    assert len(hard) == 3    # contract, stake, trusted hardware
    assert len(soft) == 1    # reputation only

def test_example_downside_awareness() -> None:
    # §Downsides: cooperative capabilities have dual-use risks
    risks = [d for d in CooperativeDownside]
    assert CooperativeDownside.EXCLUSION in risks
    assert CooperativeDownside.COERCION in risks


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal game theory (Nash equilibrium, social choice) — paper cites these
#            as adjacent areas; does not derive results; they are pre-existing theory
# uncovered: specific AI algorithm proposals — paper is a problem statement, not
#            an algorithm paper; it identifies questions, not solutions
# uncovered: detailed COVID cooperation mechanisms — illustrative vignette; the
#            specific institutional design is not modeled technically in the paper
# uncovered: cryptography / trusted hardware for commitment — mentioned as relevant;
#            not elaborated in technical depth
