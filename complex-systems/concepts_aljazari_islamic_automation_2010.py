"""
Nadarajan (2007/2010) — "Islamic Automation: A Reading of al-Jazari's
The Book of Knowledge of Ingenious Mechanical Devices (1206)"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The paper argues that al-Jazari's 1206 treatise exemplifies "Islamic automation" — a
mode of automation whose goal is submission (islam) to capricious natural forces and
divine will, not cybernetic control over them. Three key concepts emerge:
  1. Islamic automation as submission-framing vs. control-framing
  2. "Fine technology" (Hill) as a genealogical nexus linking machines/automation/robotics
  3. "Untoward automation" — programming for unpredictable rather than emergent behavior
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Iterator, Sequence


# ── Islamic cosmological frame ────────────────────────────────────────────────

class DesignIntent(Enum):
    CONTROL    = auto()   # Cybernetic / Western Industrial intent: dominate natural forces
    SUBMISSION = auto()   # Islamic automation intent: submit to / express divine will
    # The paper's central claim: al-Jazari's intent was SUBMISSION, not CONTROL.
    # "These devices need to be understood not as means to show how effectively and
    #  efficiently one could control natural forces … but as conduits of allowing these
    #  forces to play out their capricious movements" (p. 12).


@dataclass
class TawhidFrame:
    """
    Represents the Islamic philosophical principle of tawhid (oneness / unity of all things).
    In Islamic 'ilm, fields such as astronomy, mechanics, theology, and metaphysics are not
    differentiated — all knowledge terminates in the Divine (Avicenna, cited p. 4).
    """
    fields_unified: list[str]  # e.g. ["mechanics", "theology", "astronomy", "metaphysics"]
    design_intent: DesignIntent

    def is_ayat(self) -> bool:
        """
        Technological objects are a'yat (signs) — manufactured signs that manifest divine work.
        The design itself signals the maker's own islam (manner of submission).
        """
        return self.design_intent == DesignIntent.SUBMISSION


def test_example_tawhid_frame() -> None:
    frame = TawhidFrame(
        fields_unified=["mechanics", "theology", "astronomy", "philosophy", "logic"],
        design_intent=DesignIntent.SUBMISSION,
    )
    assert frame.is_ayat()

    control_frame = TawhidFrame(
        fields_unified=["mechanics"],
        design_intent=DesignIntent.CONTROL,
    )
    assert not control_frame.is_ayat()


# ── Fine technology genealogical nexus ───────────────────────────────────────

@dataclass
class FineTechnologyArtifact:
    """
    'Fine technology' (Hill's term): engineering concerned with delicate mechanisms and
    sophisticated controls — clocks, trick vessels, automata, fountains (p. 7).
    The paper uses Foucauldian genealogy to argue there is no fixed 'origin' for these;
    machines, automation, and robotics form a genealogical nexus (Herkunfts-Hypothesen).
    """
    name: str
    creator: str
    approx_date_bce_ce: int     # negative = BCE
    motive_power: list[str]     # e.g. ["water", "air", "pneumatics"]
    predecessor_influences: list[str]
    innovations: list[str]


FINE_TECHNOLOGY_LINEAGE: list[FineTechnologyArtifact] = [
    FineTechnologyArtifact(
        name="water organ / monumental water clock",
        creator="Ctesibius of Alexandria",
        approx_date_bce_ce=-300,
        motive_power=["water", "air"],
        predecessor_influences=[],
        innovations=["water-powered organ", "monumental clock"],
    ),
    FineTechnologyArtifact(
        name="Pneumatics / Automata treatises",
        creator="Hero of Alexandria",
        approx_date_bce_ce=62,
        motive_power=["pneumatics", "water"],
        predecessor_influences=["Ctesibius"],
        innovations=["pneumatic automata", "programmed theatrical devices"],
    ),
    FineTechnologyArtifact(
        name="Kitab al-Hiyal (Book of Ingenious Devices)",
        creator="Banu Musa bin Shakir",
        approx_date_bce_ce=850,
        motive_power=["hydrostatic pressure", "aerostatic pressure", "water"],
        predecessor_influences=["Hero", "Philo"],
        # crankshaft: possibly first recorded use per Hill (p. 8)
        innovations=["crankshaft", "throttling valves", "float valves", "on-off control", "unique fountains"],
    ),
    FineTechnologyArtifact(
        name="Kitab fi ma rifat al-hiyal al-handasiyya (Book of Knowledge of Ingenious Mechanical Devices)",
        creator="Ibn al-Razzaz al-Jazari",
        approx_date_bce_ce=1206,
        motive_power=["water", "air"],
        predecessor_influences=["Hero", "Philo", "Archimedes", "Banu Musa", "al-Muradi", "Ridwan"],
        # camshaft driving sequential automata: "breaks with Greco-Roman concept" (Ifrah, p. 12)
        innovations=[
            "camshaft-driven sequential automata",
            "delayed-action mechanisms",
            "feedback valve control",
            "blood-measurement automata",
            "phlebotomy distraction mechanisms",
            "multi-figure drinking-session arbiter",
        ],
    ),
]


def test_example_fine_technology_lineage() -> None:
    # Genealogical reading: no single 'origin'; each artifact reinterprets predecessors.
    creators = [a.creator for a in FINE_TECHNOLOGY_LINEAGE]
    assert "Ibn al-Razzaz al-Jazari" in creators
    # al-Jazari references all prior lineages
    jazari = next(a for a in FINE_TECHNOLOGY_LINEAGE if "al-Jazari" in a.creator)
    assert "Banu Musa" in jazari.predecessor_influences
    # Innovation count grows: each entry extends rather than merely copies
    assert len(jazari.innovations) > len(FINE_TECHNOLOGY_LINEAGE[0].innovations)


# ── Book structure: six categories (naw') ────────────────────────────────────

class CategoryType(Enum):
    WATER_CLOCKS           = auto()   # 10 chapters; includes Elephant Clock
    DRINKING_SESSION       = auto()   # 10 chapters; trick automata vessels
    DISPENSERS_PHLEBOTOMY  = auto()   # 10 chapters; blood-letting devices
    FOUNTAINS_MUSICAL      = auto()   # 10 chapters; fountains + musical automata
    WATER_RAISING          = auto()   # 5 chapters; one surviving in Damascus
    MISCELLANEOUS          = auto()   # 5 chapters; locks, latticed doors, sphere instruments


@dataclass
class Category:
    """One of al-Jazari's six naw' (categories) of hiyal (ingenious devices)."""
    type: CategoryType
    chapter_count: int
    representative_device: str
    motive_powers: list[str]


AL_JAZARI_CATEGORIES: list[Category] = [
    Category(CategoryType.WATER_CLOCKS,          10, "Elephant Clock",              ["water"]),
    Category(CategoryType.DRINKING_SESSION,      10, "Arbiter (Hakama) automaton",  ["water", "air"]),
    Category(CategoryType.DISPENSERS_PHLEBOTOMY, 10, "Two-scribe blood measurer",   ["water"]),
    Category(CategoryType.FOUNTAINS_MUSICAL,     10, "Perpetual flute fountain",    ["water", "air"]),
    Category(CategoryType.WATER_RAISING,          5, "Damascus water wheel",        ["water"]),
    Category(CategoryType.MISCELLANEOUS,          5, "Geometrical latticed door",   []),
]


def test_example_book_structure() -> None:
    total_chapters = sum(c.chapter_count for c in AL_JAZARI_CATEGORIES)
    assert total_chapters == 50
    assert len(AL_JAZARI_CATEGORIES) == 6  # six naw'


# ── Untoward automation ───────────────────────────────────────────────────────

class BehaviorMode(Enum):
    PREDICTABLE = auto()    # fully controlled rhythm (conventional cybernetic ideal)
    EMERGENT    = auto()    # self-organizing from rules (complexity theory sense)
    UNTOWARD    = auto()    # paper's term: structurally enabled difference without
                            # pre-set parameters — unpredictable by design
    # "Programming for untoward behaviour is not the same as programming emergent
    #  behaviour as the former is unpredictable by structurally enabling difference
    #  without setting the parameters of such differential effects." (p. 13)


@dataclass
class AutomatonProgram:
    """
    Represents the 'program' of an al-Jazari automaton.
    The key insight: unlike Ifrah's computing framing (modifiable control unit separate
    from material structure), Islamic untoward automata have NO such separation —
    material structure, motive power, and sequential programming are intricately
    interconnected (p. 13).
    """
    name: str
    behavior_mode: BehaviorMode
    control_separated_from_material: bool   # False for untoward Islamic automata
    delay_mechanism: bool                   # "delayed-action mechanisms" (Hill, p. 14)
    notes: str


AUTOMATON_EXAMPLES: list[AutomatonProgram] = [
    AutomatonProgram(
        name="Arbiter (Hakama) for a Drinking Session — Cat. II Ch. 3",
        behavior_mode=BehaviorMode.UNTOWARD,
        control_separated_from_material=False,
        delay_mechanism=True,   # 20-minute intervals between wine servings
        notes=(
            "Horse-and-rider rotates, stops at a party member; dancer performs half/quarter "
            "turns; servant girl pours wine; repeats ~20 times. Rider selection appears "
            "deterministic but interval variability makes it untoward."
        ),
    ),
    AutomatonProgram(
        name="Boat of Automata — Cat. II Ch. 4",
        behavior_mode=BehaviorMode.UNTOWARD,
        control_separated_from_material=False,
        delay_mechanism=True,   # ~30-minute intervals; interval lengthens as head falls
        notes=(
            "Sailors move on axles; flute and instruments play at intervals. Hill notes "
            "interval between discharges *lengthens* as static head in reservoir falls — "
            "an inherent material unpredictability al-Jazari treated as aesthetic feature."
        ),
    ),
    AutomatonProgram(
        name="Perpetual Flute — Cat. IV Ch. 10",
        behavior_mode=BehaviorMode.UNTOWARD,
        control_separated_from_material=False,
        delay_mechanism=False,  # continuous alternating cycle driven by siphon thresholds
        notes=(
            "Two tanks A/B alternately fill; siphons S/F trigger switchover via floats E/W; "
            "flute plays continuously but which tank drives it alternates. Material siphon "
            "geometry IS the program — no separable control unit."
        ),
    ),
    AutomatonProgram(
        name="Phlebotomy device with two scribes — Cat. III",
        behavior_mode=BehaviorMode.PREDICTABLE,  # measurement is accurate
        control_separated_from_material=False,
        delay_mechanism=True,   # doors open at 10-dirham (30g) increments
        notes=(
            "Deliberately mixes accurate measurement (rotating scribe with board) and "
            "distraction (scribe's back turns toward patient, 12 automated doors). Untoward "
            "in its *psychological* design: predictable measurement + unpredictable distraction."
        ),
    ),
    AutomatonProgram(
        name="Shape-changing fountains — Cat. IV",
        behavior_mode=BehaviorMode.UNTOWARD,
        control_separated_from_material=False,
        delay_mechanism=True,   # longer intervals than Banu Musa's wind/rotation triggers
        notes=(
            "Al-Jazari explicitly rejects Banu Musa's vane-rotation trigger (too fast). "
            "Longer intervals + varied shapes aim for aesthetic dwelling, not regularized "
            "rhythm. Composite result: variety and depth without predictability."
        ),
    ),
]


def test_example_untoward_automata() -> None:
    untoward = [a for a in AUTOMATON_EXAMPLES if a.behavior_mode == BehaviorMode.UNTOWARD]
    assert len(untoward) >= 3

    # Core claim: Islamic untoward automata never separate control from material
    for automaton in AUTOMATON_EXAMPLES:
        assert not automaton.control_separated_from_material

    # Delayed-action mechanisms are common but their purpose is aesthetic, not control
    with_delay = [a for a in AUTOMATON_EXAMPLES if a.delay_mechanism]
    assert len(with_delay) >= 3


# ── Control-framing vs. submission-framing comparison ────────────────────────

@dataclass
class InterpretiveFrame:
    """
    Two competing readings of the same al-Jazari devices.
    The paper argues Hill/Ifrah apply a control-framing retrospectively; the paper
    proposes a submission-framing that better accounts for cultural context.
    """
    label: str
    design_goal: str
    reading_of_delay_mechanisms: str
    reading_of_over_engineering: str    # Hill notes techniques "more sophisticated than necessary"
    reading_of_divine_will_expressions: str


CONTROL_FRAME = InterpretiveFrame(
    label="Cybernetic / Hill-Ifrah control frame",
    design_goal="Achieve automatic long-duration operation without human intervention",
    reading_of_delay_mechanisms="Means of timing control over automated movements",
    reading_of_over_engineering="Puzzling excess; simpler overflow pipe would suffice",
    reading_of_divine_will_expressions=(
        "Conventionalized speech; not analytically significant"
    ),
)

SUBMISSION_FRAME = InterpretiveFrame(
    label="Islamic submission frame (Nadarajan)",
    design_goal="Express divine will; allow capricious forces to manifest as a'yat",
    reading_of_delay_mechanisms=(
        "Aesthetic dwelling within subtle caprices; not control over timing"
    ),
    reading_of_over_engineering=(
        "Elaborate mechanisms show sophistication of divine will operating in/on world"
    ),
    reading_of_divine_will_expressions=(
        "Organic part of Islamic science framing; technically significant"
        " (Banu Musa: 'if God wills' in Model 20 for unpredictable hydrostatic vessel)"
    ),
)


def test_example_interpretive_frames() -> None:
    # Both frames apply to the same physical artifacts; they differ in attributed intent
    assert CONTROL_FRAME.label != SUBMISSION_FRAME.label
    assert "divine" not in CONTROL_FRAME.reading_of_over_engineering.lower()
    assert "divine" in SUBMISSION_FRAME.reading_of_over_engineering.lower()


# ── Perpetual flute state machine ─────────────────────────────────────────────

@dataclass
class SiphonTank:
    """One of the two alternating tanks in the Perpetual Flute (Cat. IV Ch. 10)."""
    name: str                     # "A" or "B" in al-Jazari's description
    fill_hole: str                # "P" or "Q"
    siphon: str                   # "S" or "F"
    air_pipe: str                 # "J" or "D"
    float_name: str               # "E" or "W"
    input_pipe_end: str           # "H" or "T"


TANK_A = SiphonTank(name="A", fill_hole="P", siphon="S", air_pipe="J", float_name="E", input_pipe_end="H")
TANK_B = SiphonTank(name="B", fill_hole="Q", siphon="F", air_pipe="D", float_name="W", input_pipe_end="T")


def perpetual_flute_cycle(steps: int) -> Iterator[tuple[str, str]]:
    """
    Simulate the alternating fill-drain cycle of the Perpetual Flute.
    Yields (active_tank_name, flute_state) for each step.

    The material geometry (hole P narrower than end H) ensures fill is slower than
    drain, creating the siphon-trigger threshold that IS the program (p. 11).
    """
    tanks = [TANK_A, TANK_B]
    for i in range(steps):
        active = tanks[i % 2]
        yield (active.name, f"flute driven by air from pipe {active.air_pipe}")


def test_example_perpetual_flute_cycle() -> None:
    cycle = list(perpetual_flute_cycle(4))
    assert cycle[0] == ("A", "flute driven by air from pipe J")
    assert cycle[1] == ("B", "flute driven by air from pipe D")
    assert cycle[2] == ("A", "flute driven by air from pipe J")
    assert cycle[3] == ("B", "flute driven by air from pipe D")


# ── Genealogical method (Foucault/Nietzsche) ─────────────────────────────────

@dataclass
class GenealogicalReading:
    """
    The paper applies Foucault's genealogical method (via Nietzsche) to the history of
    fine technology — rejecting Ursprung (fixed origin) in favor of Herkunfts-Hypothesen
    (descent-hypothesis): things have no eternal essence; meaning is reinterpreted at
    each historical moment (p. 6).
    """
    subject: str
    rejects_ursprung: bool          # True: no fixed origin sought
    suspends_utility_rationale: bool  # True: instrumental logic bracketed during reading
    listens_to_historical_singularity: bool

    def is_genealogical(self) -> bool:
        return (
            self.rejects_ursprung
            and self.suspends_utility_rationale
            and self.listens_to_historical_singularity
        )


def test_example_genealogical_reading() -> None:
    reading = GenealogicalReading(
        subject="al-Jazari's Book of Knowledge",
        rejects_ursprung=True,
        suspends_utility_rationale=True,
        listens_to_historical_singularity=True,
    )
    assert reading.is_genealogical()

    conventional = GenealogicalReading(
        subject="Conventional historiography of automata",
        rejects_ursprung=False,       # seeks the original controlling machine
        suspends_utility_rationale=False,
        listens_to_historical_singularity=False,
    )
    assert not conventional.is_genealogical()


# ── Phlebotomy distraction device state machine ───────────────────────────────

DIRHAM_PER_DOOR = 10      # each door opens when 10 dirhams (~30g) of blood collected
TOTAL_DOORS     = 12      # 12 automated doors in the castle motif


def phlebotomy_device_sequence(
    blood_collected_grams: Sequence[float],
) -> list[tuple[float, str]]:
    """
    Model the alternating measurement/distraction outputs of the two-scribe
    phlebotomy device (Cat. III, pp. 13-14).

    At each blood threshold (10 dirhams = ~30g), a door opens revealing a servant
    with a board reading 'ten'. Between thresholds, the rotating scribe's back
    faces the patient (distraction). Returns events with their cumulative volume.
    """
    # 1 dirham ≈ 3g; 10 dirhams ≈ 30g
    grams_per_door = DIRHAM_PER_DOOR * 3.0
    events: list[tuple[float, str]] = []
    next_threshold = grams_per_door
    cumulative = 0.0

    for g in blood_collected_grams:
        cumulative += g
        if cumulative >= next_threshold:
            door_num = int(next_threshold / grams_per_door)
            events.append((cumulative, f"door {door_num} opens: servant shows 'ten'"))
            next_threshold += grams_per_door
        else:
            events.append((cumulative, "scribe back toward patient (distraction active)"))

    return events


def test_example_phlebotomy_sequence() -> None:
    # Simulate 4 measurements of 10g each
    result = phlebotomy_device_sequence([10.0, 10.0, 10.0, 10.0])
    # First three readings: distraction (cumulative < 30g threshold)
    assert "distraction" in result[0][1]
    assert "distraction" in result[1][1]
    # Third reading hits 30g threshold exactly
    assert "door" in result[2][1]
    assert "distraction" in result[3][1]


# ── Abbasid institutional context ────────────────────────────────────────────

@dataclass
class AbbasidInstitution:
    """
    The Abbasid Caliphate (758–1258 CE) created institutional infrastructure that
    enabled systematic integration of Greek, Sanskrit, and Chinese knowledge into
    Islamic science and technology (pp. 3-4).
    """
    name: str
    arabic_name: str
    founded_approx_ce: int
    function: str
    volumes_by_950_ce: int | None


ABBASID_INSTITUTIONS: list[AbbasidInstitution] = [
    AbbasidInstitution(
        name="Treasury of Knowledge",
        arabic_name="Khizanat al-Hikma",
        founded_approx_ce=830,
        function="Library; repository of translated Greek, Sanskrit, Chinese texts",
        volumes_by_950_ce=400_000,
    ),
    AbbasidInstitution(
        name="House of Wisdom",
        arabic_name="Bayt-al-Hikma",
        founded_approx_ce=830,
        function="Research institute; organized translation initiatives under al-Ma'mun",
        volumes_by_950_ce=None,
    ),
]


def test_example_abbasid_institutions() -> None:
    library = next(i for i in ABBASID_INSTITUTIONS if "Treasury" in i.name)
    assert library.volumes_by_950_ce == 400_000
    # Both founded under al-Ma'mun's rule (819–833 CE)
    for inst in ABBASID_INSTITUTIONS:
        assert 819 <= inst.founded_approx_ce <= 833


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: Elephant Clock full mechanism — paper describes it only visually/briefly; full gear train not analyzed
# uncovered: Banu Musa Model 20 trick vessel internals — referenced but siphon details not fully reproduced in the text
# uncovered: al-Jazari's water-raising machines — paper mentions Damascus survivor but gives no mechanical detail
# uncovered: Robotic arts applications — paper concludes with implications for robotic arts practice but leaves these programmatic
# uncovered: Comparative analysis of Banu Musa vs. al-Jazari fountain change intervals — qualitative only in the source
