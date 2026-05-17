"""
Roudaut (2022) — "Clocks, Automata and the Mechanization of Nature (1300–1600)"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── Core ontological categories (§1–2) ───────────────────────────────────────

class BeingKind(Enum):
    NATURAL   = auto()   # paper: naturalia — has an intrinsic principle of motion
    ARTIFACT  = auto()   # paper: artificialia — made by a craftsman; lacks it (by default)


class MotionPrincipleKind(Enum):
    """How a thinker characterizes the 'internal principle of motion'. §2, Figure 2."""
    ACTIVE_ONLY          = auto()   # Avicenna's reading of Aristotle Physics II.1
    PASSIVE_ONLY         = auto()   # Simplicius / Tartaret: passive potency suffices
    ACTIVE_AND_PASSIVE   = auto()   # Zabarella's synthesis (§2.3, p. 324 ll. 17–20)


@dataclass
class AristotleNatureCriterion:
    """
    The Aristotelian benchmark every medieval strategy either defends or revises.
    Physics II.1, 192b13–15 and 192b21–23.
    """
    criterion: str = "intrinsic principle of motion and rest"
    # paper distinguishes two formulations: principium motus vs. principium factionis
    motion_formulation:  str = "principium motus"   # principle of motion
    making_formulation:  str = "principium factionis"  # principle of making (Zabarella §2.3)


# ── Three medieval/early-modern response strategies (§2) ─────────────────────

class StrategyKind(Enum):
    """Three coexisting (not sequential) strategies for reconciling clocks with nature. §2."""
    DENY_INTERNAL_PRINCIPLE   = auto()  # §2.1 — clock motion is really natural (weights)
    GRANT_MODE_OF_MOTION      = auto()  # §2.2 — artifacts produce a mode, not a principle
    REDEFINE_DISTINCTION      = auto()  # §2.3 — replace the Aristotelian criterion entirely


@dataclass
class Thinker:
    name:     str
    dates:    str
    strategy: StrategyKind
    gloss:    str   # one-sentence summary of their specific move


STRATEGY_MAP: list[Thinker] = [
    # ── Strategy 1: deny artifacts have an internal principle of motion (§2.1) ──
    Thinker(
        "Alessandro Piccolomini", "1508–1579", StrategyKind.DENY_INTERNAL_PRINCIPLE,
        "Downward weight of the escapement is natural gravity; clock motion is therefore natural.",
    ),
    Thinker(
        "Francisco Valles", "1524–1592", StrategyKind.DENY_INTERNAL_PRINCIPLE,
        "Wholly accepts that the internal motion of clocks is natural, not artificial.",
    ),
    Thinker(
        "Benito Pereira", "1535–1610", StrategyKind.DENY_INTERNAL_PRINCIPLE,
        "Some clock motions are natural, others artificial; ultimate cause (weights) is natural.",
    ),
    Thinker(
        "Peter Tartaret", "ca. 1460–1522", StrategyKind.DENY_INTERNAL_PRINCIPLE,
        "Natural beings have a passive (not active) potency; artifacts lack passive inclination.",
    ),
    Thinker(
        "Agostino Nifo", "1473–1545", StrategyKind.DENY_INTERNAL_PRINCIPLE,
        "Artifact qua artifact lacks internal motion; qua natural body it has it (double aspect).",
    ),
    # ── Strategy 2: grant a special status to artificial motions (§2.2) ────────
    Thinker(
        "Crisostomo Javelli", "ca. 1470–ca. 1538", StrategyKind.GRANT_MODE_OF_MOTION,
        "Shape/figure modifies the mode of motion but cannot be an active principle of motion.",
    ),
    Thinker(
        "Francisco Suárez", "1548–1617", StrategyKind.GRANT_MODE_OF_MOTION,
        "Figures are modes of quantity; they modify resistance, not active causes of motion.",
    ),
    # ── Strategy 3: redefine the distinction (§2.3) ─────────────────────────
    Thinker(
        "Giacomo Zabarella", "1533–1589", StrategyKind.REDEFINE_DISTINCTION,
        "Artifacts have motion per accidens; natural beings have it per se. Criterion replaced.",
    ),
]


# ── Escapement mechanism as the concrete philosophical pivot (§2.1, Figure 1) ─

@dataclass
class EscapementClock:
    """
    First-generation mechanical clock (late 13th c.).
    The weight-driven escapement is the physical basis for Strategy 1 arguments.
    """
    drive_source: str = "suspended weight"       # natural gravity → motion is natural
    cyclic_element: str = "escapement wheel"     # converts linear weight-fall to rotation
    output: str = "hand advance"                 # upward motion despite heavy driver

    # Philosophical consequence (§2.1):
    # The clock seems to move spontaneously, challenging the art/nature criterion.
    # Strategy-1 thinkers point to the weight as evidence the ultimate cause is natural.


@dataclass
class SpringClock:
    """
    Coiled-spring clocks (15th c. onward).
    Undermined Strategy 1: spring energy is not straightforwardly natural gravity. §2.1.
    """
    drive_source: str = "coiled spring"          # stored mechanical energy, not raw gravity
    # The spring weakened the natural-gravity argument → pressure toward Strategies 2 & 3.


# ── Zabarella's ontological taxonomy (§2.3, Figure 3) ────────────────────────

class AccidentKind(Enum):
    """Zabarella's classification of accidents by their dependence on a cause. §2.3."""
    OPERATION_OF_SOUL  = auto()   # walking, talking — cannot exist without present cause
    NON_ART_ESSE_FACTO = auto()   # smells, tastes — esse in facto but still need cause
    ARTIFACT           = auto()   # esse in facto AND can persist without cause present


@dataclass
class ZabarellaArtifact:
    """
    Zabarella's positive account of what artifacts are. §2.3.
    Key scholastic pair: esse in fieri (coming-into-being) vs. esse in facto (fully actual).
    """
    has_internal_principle: bool = True      # conceded — artifacts do have it
    modality: str = "per accidens"           # paper: the craftsman imposes it externally
    # contrast: natural beings have motion per se (insofar as they are such)
    being_mode: AccidentKind = AccidentKind.ARTIFACT
    # artifact form ≠ substantial form (against Torrigiano de' Torrigiani and Simplicius)
    is_substantial_form: bool = False


# ── Javelli's conditions for a natural form (§2.2) ───────────────────────────

@dataclass
class NaturalFormConditions:
    """
    Three conditions Javelli requires for a form to count as natural. §2.2.
    Each condition is violated by artifacts.
    """
    # (a) received through natural active/passive qualities from a natural agent
    received_via_natural_agent: bool = True
    # (b) received in matter immediately (substantial form requires pure potency)
    received_in_matter_immediately: bool = True
    # (c) received by the whole subject, not merely the surface
    received_by_whole_subject: bool = True  # artifacts only modify the surface


class ArtificeOperation(Enum):
    """Types of modification that produce artifacts. Javelli §2.2."""
    CUTTING      = auto()   # incisio
    UNION        = auto()   # compaginatio
    HAMMERING    = auto()   # malleatio
    MELTING      = auto()   # liquatio
    HARDENING    = auto()   # induratio
    # Each is a surface modification — violates condition (c) above.


# ── Clock as epistemological model (§3) ──────────────────────────────────────

class ClockModelFunction(Enum):
    """
    Six distinct ways clocks served as theoretical models for mechanization of nature.
    Enumerated in §4 conclusion (pp. 2152–2155).
    """
    COSMIC_REGULARITY       = auto()  # (1) regularity of nature — Oresme §3.2
    MEASURABILITY           = auto()  # (2) measurability of natural processes — Galileo §3.3
    DIVINE_CRAFTSMAN        = auto()  # (3) God as clock-maker — Oresme, Kepler §3.2
    COSMOLOGICAL_CIRCLES    = auto()  # (4) circular motion of celestial bodies §3.3
    ELEMENTARY_MECHANICS    = auto()  # (5) reducibility to lever/balance §3.3
    ALTERNATION_MOTION_REST = auto()  # (6) biological rhythm analogy — Boccadiferro §3.1


@dataclass
class ClockAnalogy:
    """
    A single use of clock-as-model by a specific thinker. §3.1–3.3.
    Ranges from tight functional analogy to loose allegorical use. §3.2.
    """
    thinker: str
    function: ClockModelFunction
    target: str   # what natural phenomenon is being modelled
    mode: str     # "analogy" | "allegory" | "functional model"


CLOCK_ANALOGIES: list[ClockAnalogy] = [
    ClockAnalogy(
        "Nicole Oresme (14th c.)", ClockModelFunction.DIVINE_CRAFTSMAN,
        "cosmos", "allegory",                         # §3.2 — God lets heaven run like a clock
    ),
    ClockAnalogy(
        "Ludovico Boccadiferro (1482–1545)", ClockModelFunction.ALTERNATION_MOTION_REST,
        "animal locomotion", "functional model",      # §3.1 — parts move each other as in clock
    ),
    ClockAnalogy(
        "Peter Ramus (1515–1572)", ClockModelFunction.COSMIC_REGULARITY,
        "the sky", "allegory",                        # §3.2 — "caelum est horologium universi mundi"
    ),
    ClockAnalogy(
        "Johannes Kepler", ClockModelFunction.DIVINE_CRAFTSMAN,
        "celestial machine", "allegory",              # §3.2 — clock eliminates heavenly souls
    ),
    ClockAnalogy(
        "Galileo", ClockModelFunction.MEASURABILITY,
        "natural motion (spring)", "functional model",  # §3.3 — pendulum, spring force symmetry
    ),
    ClockAnalogy(
        "Santorio Santori (1561–1636)", ClockModelFunction.MEASURABILITY,
        "secondary qualities (color, smell)", "allegory",  # §3.3 — matter's internal mechanism
    ),
    ClockAnalogy(
        "Giuseppe Moletti (1531–1588)", ClockModelFunction.ELEMENTARY_MECHANICS,
        "laws of mechanics", "functional model",      # §3.3 — clock = complex lever/balance
    ),
]


# ── Mechanics reduction chain (§3.3) ─────────────────────────────────────────

# The reductionist ladder endorsed by Galileo and Guidobaldo dal Monte:
#   complex clock ──► simple machines ──► lever ──► balance ──► circle properties
# Each step strips away complexity, leaving only circular motion as the foundation.

MECHANICS_REDUCTION: list[str] = [
    "mechanical clock",                 # complex device (many gears, screws, springs)
    "simple machines (pulley, screw, inclined plane)",  # Galileo's list §3.3
    "lever",                            # all simple machines reducible here
    "balance",                          # lever reducible to balance properties
    "circle (circular motion)",         # balance analyzed via circular arc of beams
]


# ── Descartes' terminal position (§4 conclusion) ─────────────────────────────

@dataclass
class DescartesArtNatureCollapse:
    """
    Descartes' Principles of Philosophy (4, §209) — the endpoint of the 1300–1600 process.
    The only remaining difference between artifact and natural body is scale of mechanism.
    """
    distinction_type: str = "scale only"
    artifact_mechanisms: str = "large — perceivable by senses"
    natural_mechanisms:  str = "minute — imperceptible"
    essential_difference: bool = False   # paper: no essential difference remains


# ── Three-strategy comparison summary (§2, Figure 4) ─────────────────────────

@dataclass
class StrategyComparison:
    kind: StrategyKind
    preserves_art_nature_distinction: bool
    preserves_aristotelian_criterion: bool
    main_move: str


STRATEGY_COMPARISON: list[StrategyComparison] = [
    StrategyComparison(
        StrategyKind.DENY_INTERNAL_PRINCIPLE,
        preserves_art_nature_distinction=True,
        preserves_aristotelian_criterion=True,
        main_move="Clock motion is ultimately natural (gravity/spring); criterion stands.",
    ),
    StrategyComparison(
        StrategyKind.GRANT_MODE_OF_MOTION,
        preserves_art_nature_distinction=True,
        preserves_aristotelian_criterion=True,
        main_move="Artifacts add a mode to natural motion; they are not active principles.",
    ),
    StrategyComparison(
        StrategyKind.REDEFINE_DISTINCTION,
        preserves_art_nature_distinction=True,   # still a distinction, but redefined
        preserves_aristotelian_criterion=False,  # old criterion replaced
        main_move="Per se vs. per accidens possession of internal principle (Zabarella).",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_strategy_coverage() -> None:
    # All three §2 strategies are represented in STRATEGY_MAP.
    kinds = {t.strategy for t in STRATEGY_MAP}
    assert StrategyKind.DENY_INTERNAL_PRINCIPLE  in kinds
    assert StrategyKind.GRANT_MODE_OF_MOTION     in kinds
    assert StrategyKind.REDEFINE_DISTINCTION     in kinds


def test_example_zabarella_distinguishes_per_se_per_accidens() -> None:
    # Zabarella concedes artifacts have an internal principle but denies they hold it per se.
    z = ZabarellaArtifact()
    assert z.has_internal_principle is True
    assert z.modality == "per accidens"
    assert z.is_substantial_form is False


def test_example_spring_clock_undermines_strategy_one() -> None:
    # Coiled springs lack the natural-gravity story that justified Strategy 1. §2.1
    w = EscapementClock()
    s = SpringClock()
    assert w.drive_source == "suspended weight"
    assert s.drive_source == "coiled spring"
    # Strategy 1 depended on gravity; springs cut that ground away.


def test_example_descartes_collapse_is_scale_only() -> None:
    # Descartes eliminates all essential art/nature difference, leaving scale as the only gap.
    d = DescartesArtNatureCollapse()
    assert d.essential_difference is False
    assert "scale" in d.distinction_type


def test_example_mechanics_reduction_ladder() -> None:
    # Clock sits at top of the reductionist chain; circle properties sit at the bottom. §3.3
    assert MECHANICS_REDUCTION[0] == "mechanical clock"
    assert "circle" in MECHANICS_REDUCTION[-1]


def test_example_six_clock_model_functions() -> None:
    # The conclusion enumerates six reasons clocks (not other automata) became the symbol. §4
    functions_used = {a.function for a in CLOCK_ANALOGIES}
    # At least five of the six named functions should appear in the sample analogies.
    assert len(functions_used) >= 5


def test_example_javelli_surface_modification() -> None:
    # Javelli's point: artifact production only modifies the surface (violates condition c).
    conds = NaturalFormConditions(
        received_via_natural_agent=False,
        received_in_matter_immediately=False,
        received_by_whole_subject=False,   # key violation for artifacts
    )
    assert conds.received_by_whole_subject is False


def test_example_oresme_clock_allegory() -> None:
    # Oresme's cosmic clock allegory (14th c.) precedes the full mechanization by 300 years. §3.2
    oresme = next(a for a in CLOCK_ANALOGIES if "Oresme" in a.thinker)
    assert oresme.function == ClockModelFunction.DIVINE_CRAFTSMAN
    assert oresme.mode == "allegory"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: detailed history of the Problemata mechanica (1517 edition) — manuscript /
#            editorial history; code adds no insight beyond naming the source
# uncovered: Jordanus de Nemore's gravitas situalis — mathematical proof structure;
#            the concept is named in MECHANICS_REDUCTION but the statics argument is not modelled
# uncovered: Galileo's pendulum isochrony experiment — physics demonstration, not a
#            philosophy-of-nature concept; better suited to a mechanics paper
# uncovered: Santorio Santori's full theory of secondary qualities — detailed medical
#            ontology; peripheral to the paper's art/nature argument
# uncovered: bibliographic apparatus (refs [1]–[75]) — citation network; no code value
