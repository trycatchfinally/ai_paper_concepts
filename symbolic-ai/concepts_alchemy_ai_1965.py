"""
Dreyfus (1965) — "Alchemy and Artificial Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum


# ── Four Areas of Intelligent Activity ───────────────────────────────────────
# Dreyfus's core taxonomy: four types of tasks, ranked by programmability.
# Areas I and II are programmable because they do not require uniquely human
# forms of information processing; Areas III and IV do.
#
# The argument: AI has had success in I and II, but systematic failure in III/IV
# reveals structural limits of the digital-computer model of mind.

class IntelligenceArea(str, Enum):
    AREA_I   = "simple_formal"        # formal rule systems: logic, arithmetic, chess (limited search)
    AREA_II  = "complex_formal"       # complex formal systems: advanced theorem proving, chess endgames
    AREA_III = "non_formal_simple"    # pattern recognition, language translation — requires fringe/ambiguity
    AREA_IV  = "non_formal_complex"   # creative, social, open-ended intelligence — fully human


# ── Three Human Forms of Information Processing ───────────────────────────────
# Paper §Summary: the three forms that digital programs "systematically exclude."
# These are not optional features — they are structural prerequisites for Areas III/IV.

class HumanProcessingForm(str, Enum):
    FRINGE_CONSCIOUSNESS    = "fringe"     # peripheral/tacit awareness; Gestalt figure/ground; James's "fringe"
    ESSENCE_ACCIDENT_DISCRIM = "essence"   # distinguishing essential from incidental features of a concept
    AMBIGUITY_TOLERANCE     = "ambiguity"  # holding multiple interpretations without collapse to one


# ── Programmability Matrix ────────────────────────────────────────────────────
# Maps each area to which human-processing forms it requires, and whether it is
# programmable on a classical digital computer.

@dataclass(frozen=True)
class AreaProfile:
    area:              IntelligenceArea
    requires_fringe:   bool   # needs fringe-consciousness processing
    requires_essence:  bool   # needs essence/accident discrimination
    requires_ambiguity: bool  # needs ambiguity tolerance
    programmable:      bool   # claim: can be fully implemented on a digital computer

AREA_PROFILES: list[AreaProfile] = [
    AreaProfile(IntelligenceArea.AREA_I,   False, False, False, True),
    AreaProfile(IntelligenceArea.AREA_II,  False, False, False, True),
    AreaProfile(IntelligenceArea.AREA_III, True,  True,  True,  False),
    AreaProfile(IntelligenceArea.AREA_IV,  True,  True,  True,  False),
]


def is_programmable(area: IntelligenceArea) -> bool:
    """Return Dreyfus's verdict: can this area be fully programmed? (§Summary)"""
    for profile in AREA_PROFILES:
        if profile.area == area:
            return profile.programmable
    return False


# ── The Continuum Assumption (the target of Dreyfus's critique) ───────────────
# The dominant AI assumption of the 1950s-60s: intelligence lies on a single
# continuum and digital computers need only progress along it. Dreyfus argues
# the continuum is broken — the jump from II to III is not gradual.

@dataclass(frozen=True)
class ContinuumAssumption:
    """
    The belief Dreyfus challenges. Feigenbaum & Feldman (1963) stated it baldly:
    "There is no reason to suppose that we shall never get there [human-level AI].
    None whatever."
    """
    claim: str = "All intelligent activity lies on a continuous scale of complexity"
    corollary: str = "Progress on low-complexity tasks guarantees eventual success on high-complexity ones"
    dreyfus_rebuttal: str = (
        "Areas of intelligent activity are discontinuous; "
        "Areas III/IV require processing modes absent from digital computation"
    )


# ── Alchemy Analogy ───────────────────────────────────────────────────────────
# The paper's central metaphor: early AI successes parallel alchemy's early
# successes (distilling quicksilver). Persistence despite structural failure =
# mistaking level-specific successes for progress toward a different goal.
#
# Resolution: chemistry (the right level) replaced alchemy. Dreyfus hints that
# non-digital automata may be needed for Areas III/IV — the human brain being
# "the only existing prototype."

@dataclass(frozen=True)
class AlchemyAnalogy:
    historic_success:   str   # what the alchemists could do
    actual_goal:        str   # what they were trying to do
    structural_error:   str   # why the approach could not bridge the gap
    resolution:         str   # what actually worked

DREYFUS_ANALOGY = AlchemyAnalogy(
    historic_success  = "Distilling quicksilver from dirt (partial chemical operations)",
    actual_goal       = "Transmuting lead into gold (full elemental transformation)",
    structural_error  = "Operating at the alchemic level; no pathway to the chemical level",
    resolution        = "Abandoning alchemic level; reaching nuclear/chemical level after 300 years",
)

AI_ANALOGY = AlchemyAnalogy(
    historic_success  = "Game-playing and formal theorem proving (Areas I and II)",
    actual_goal       = "Full human-level intelligence (Areas III and IV)",
    structural_error  = (
        "Digital information processing; no pathway to fringe/essence/ambiguity forms"
    ),
    resolution        = "Non-digital automata; human-computer symbiosis for transition period",
)


# ── Human-Computer Symbiosis (Dreyfus's positive proposal) ────────────────────
# Rather than full AI replacement, a partnership that leverages the strengths
# of each: computers handle digital/formal subproblems, humans handle the rest.
# Cites Bar-Hillel, Oettinger, Pierce; quotes Shannon and Rosenblith on mixing.

@dataclass
class SymbiosisTask:
    domain:         str   # problem domain
    computer_role:  str   # what the digital machine contributes
    human_role:     str   # what the human contributes (requiring Areas III/IV)

SYMBIOSIS_EXAMPLES: list[SymbiosisTask] = [
    SymbiosisTask(
        domain        = "Chess",
        computer_role = "Counting out alternatives in targeted endgame regions",
        human_role    = "Recognizing interesting areas via fringe consciousness",
    ),
    SymbiosisTask(
        domain        = "Machine translation",
        computer_role = "Dictionary lookup and syntactic substitution",
        human_role    = "Disambiguating semantic/pragmatic meaning",
    ),
    SymbiosisTask(
        domain        = "Pattern recognition",
        computer_role = "Detecting complex patterns excluded by human perceptual biases",
        human_role    = "Defining what counts as a meaningful pattern",
    ),
]


# ── Representational Critique (precursor to Brooks 1991) ─────────────────────
# Dreyfus's argument anticipates later embodied AI: the attempt to represent
# everything in discrete, determinate symbolic form is the problem.
# Key quote: "Is an exhaustive analysis of human intelligent behavior into
# discrete and determinate operations possible? ... The answer seems to be No."

@dataclass(frozen=True)
class RepresentationCritique:
    target:       str   # what AI systems do
    problem:      str   # why it fails
    consequence:  str   # what breaks

REPR_CRITIQUE = RepresentationCritique(
    target      = "Encoding world knowledge as discrete, determinate symbol structures",
    problem     = "Human cognition relies on fringe/ambiguity processing that is not discretizable",
    consequence = (
        "Systems succeed on formal tasks where discrete encoding is adequate; "
        "fail systematically where it is not (pattern recognition, translation, planning)"
    ),
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_area_classification() -> None:
    # Classify tasks by area and check programmability verdict
    assert is_programmable(IntelligenceArea.AREA_I)   # arithmetic, simple games — YES
    assert is_programmable(IntelligenceArea.AREA_II)  # complex formal systems — YES
    assert not is_programmable(IntelligenceArea.AREA_III)  # pattern recognition — NO
    assert not is_programmable(IntelligenceArea.AREA_IV)   # open-ended cognition — NO


def test_example_human_processing_required() -> None:
    # Show which areas need which human processing forms
    needs_fringe = [p.area for p in AREA_PROFILES if p.requires_fringe]
    # only Areas III and IV require fringe consciousness
    assert IntelligenceArea.AREA_III in needs_fringe
    assert IntelligenceArea.AREA_IV  in needs_fringe
    assert IntelligenceArea.AREA_I   not in needs_fringe


def test_example_continuum_assumption() -> None:
    # The assumption Dreyfus targets, and his rebuttal
    assumption = ContinuumAssumption()
    # The alchemist's error: confusing level-specific success with linear progress
    assert "discontinuous" in assumption.dreyfus_rebuttal


def test_example_alchemy_analogy() -> None:
    # Structural parallel between alchemy failure and AI failure mode
    assert AI_ANALOGY.historic_success != AI_ANALOGY.actual_goal  # the gap is the point
    assert "non-digital" in AI_ANALOGY.resolution.lower()


def test_example_symbiosis() -> None:
    # Human-computer symbiosis as the practical near-term proposal
    domains = [t.domain for t in SYMBIOSIS_EXAMPLES]
    assert "Chess" in domains
    assert "Machine translation" in domains


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific psychological studies cited (Newell/Shaw/Simon protocols) —
#            empirical evidence for the fringe-consciousness claim; better grasped
#            by reading the primary protocols than by code
# uncovered: Merleau-Ponty / Heidegger phenomenological grounding —
#            philosophical underpinnings of the human-processing forms; code does
#            not illuminate intentionality or being-in-the-world
# uncovered: information theory debate (Shannon on mixed digital/analog nervous system) —
#            the quoted exchange is a historical-contextual point, not an algorithm
# uncovered: Gestalt psychology (figure/ground, fringe) mechanics —
#            neuropsychological basis for fringe consciousness; would require a
#            vision/perception model far beyond the paper's scope
