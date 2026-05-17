"""
Jones-Imhotep (2020) — "The ghost factories: histories of automata and artificial life"
History and Technology 36:1, 3–29. DOI: 10.1080/07341512.2020.1757972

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

# ── Core Distinctions ─────────────────────────────────────────────────────────

class MechanistTradition(Enum):
    BRUTE   = auto()   # paper: "classical mechanism" — inert matter driven by external agency (Descartes, Newton, Boyle)
    ACTIVE  = auto()   # paper: "active mechanism"   — agency originates inside the machine (Spinoza, Leibniz)

class AutonomyKind(Enum):
    APPARENT   = auto()  # paper: "autonomy" — the designed illusion that a machine moves itself; a prior, mundane effect
    GENUINE    = auto()  # paper: "agency"   — true intrinsic capacity to act; neither predetermined nor random (Riskin §1)

# ── The Ghost Factory Structure ────────────────────────────────────────────────

@dataclass
class HiddenLabor:
    """
    The concealed organic/human inputs that underpin the illusion of machine self-action.
    Vaucanson's 1745 Mercure de France account eventually revealed: a horse, moving water,
    a man, an eight-year-old child — all hidden at the bottom of his 'self-weaving' loom (pp. 3–4).
    """
    actors: list[str]               # e.g. ["horse", "water wheel", "man", "child"]
    visible_to_audience: bool = False  # paper: the key erasure; must be False for illusion to hold

@dataclass
class GhostFactory:
    """
    Capsule for Vaucanson's 1745 vision: a factory floor where machines appear to operate
    themselves while a lone girl merely watches. Embodies the 'disappearing trick' that the
    paper argues has never stopped being played (pp. 3–4, 9–10).
    """
    machines:     list[str]           # the visible actors ("four weaving looms")
    visible_minder: str               # paper: the lone girl — the only human visible on stage
    hidden_labor: HiddenLabor         # the concealed human/organic inputs
    sanctioned:   bool = True         # paper: erasures must be "officially certified" to count as true autonomy (p. 16)

# ── Enlightenment Automaton Typology ──────────────────────────────────────────

class AutomatonRole(Enum):
    ANDROID          = auto()   # individual human-form android (flute-player, harpsichord player)
    AUTOMATON_THEATER = auto()  # paper: "automaton theaters" — animated scenes with many figures (pp. 7–8, 14)
    FACTORY_MACHINE  = auto()   # industrial automatic loom, Jacquard-style device
    STAGE_PROP       = auto()   # theatrical machinery embedded in performance spaces

@dataclass
class AutomatonTheater:
    """
    Mechanically animated tableau distinct from individual androids; often featured more
    description than the androids in the same exhibition pamphlet (Jaquet-Droz London
    exhibit, pp. 7–8). The paper uses these to argue automata were designed to produce
    theatrical *effects* — wonder, amusement, surprise — not only philosophical arguments.
    """
    size_ft: tuple[float, float, float]  # width × depth × height, e.g. (4.5, 4.5, 3.0)
    scene_description: str               # e.g. "Swiss mountain landscape with shepherds, mill, rivulet"
    narrative_sequence: list[str]        # ordered actions: peasant leaves, grinds grain, returns
    mechanism: str = "clockwork"         # paper: cams, studded barrels, linkages (Voskuhl Ch. 4 cited p. 14)

@dataclass
class Android:
    """
    Individual human-form automaton. Paper focuses on two music-playing 'women' androids
    (Voskuhl's subject): La musicienne (Jaquet-Droz, 1772–74) and La joueuse de tympanon
    (Roentgen & Kinzing, 1785). Ten such androids are known from 1730–1810 (p. 12).
    """
    name:           str
    maker:          str
    year:           int
    action:         str               # e.g. "plays harpsichord", "writes with pen"
    modeled_gender: str               # paper: "women automata" — gendered performance of sentiment (pp. 12–14)
    exhibited_city: Optional[str] = None

# ── Canguilhem's Décalage Mechanism ───────────────────────────────────────────

@dataclass
class EnergyStorage:
    """
    The paper's central technical concept (via Canguilhem, pp. 9–10): when a mechanism
    stores organic/human labor (coiled spring, raised water, hoisted weight) and releases
    it later, the temporal gap (paper: 'décalage') allows observers to forget the
    human input. This lag is the physical substrate of the autonomy illusion.
    """
    storage_medium: str              # e.g. "coiled spring", "raised water", "compressed air"
    energy_source:  str              # e.g. "human winding", "watermill", "animal power"
    decalage_seconds: Optional[float] = None  # time gap between storage moment and release moment

def autonomy_illusion_possible(storage: EnergyStorage) -> bool:
    """
    Canguilhem's claim: the illusion that a machine is self-acting is only possible
    once organic labor is stored and deferred, so the living source appears disconnected
    from the mechanical effect. Returns True when a real décalage is present.
    """
    return storage.decalage_seconds is not None and storage.decalage_seconds > 0

# ── Sanctioned vs. Fraudulent Autonomy ────────────────────────────────────────

class AutonomyCertification(Enum):
    CERTIFIED   = auto()   # paper: Basel authorities commissioned Bernoulli family inspections to verify
    FRAUDULENT  = auto()   # paper: "machinations" — historically linked to deceit and trickery (p. 16)
    UNCERTIFIED = auto()   # not yet evaluated

@dataclass
class InspectionVerdict:
    """
    Enlightenment authorities (Basel) policed a distinction between authentic 'self-moving'
    machines and mere deceptions — not the human/machine boundary but the authentic/fraudulent
    one. Only officially certified erasures were acceptable (pp. 15–16).
    """
    device_description: str
    inspector:          str              # e.g. "Bernoulli family, University of Basel"
    verdict:            AutonomyCertification
    method_approved:    Optional[str] = None  # what counted as genuine self-motion

# ── Classical vs. Romantic Machine Typology (Tresch) ─────────────────────────

class MachineEra(Enum):
    CLASSICAL = auto()   # paper: "classical machines" — balances, levers, clocks; stable, detached, objective
    ROMANTIC  = auto()   # paper: "romantic machines" — steam engine, daguerreotype; flexible, active, social

@dataclass
class CosmogramArtifact:
    """
    Tresch's concept: artifacts that inscribe actual or aspirational social and natural worlds
    (pp. 18–19). Examples: Ampère's classification of sciences, Humboldt's nature views,
    Saint-Simonian temple, Comte's calendars.
    """
    creator: str
    artifact: str            # concrete object or representation
    claim_about_cosmos: str  # what social/natural order it inscribes
    era: MachineEra = MachineEra.ROMANTIC

@dataclass
class MilieuConcept:
    """
    Paper: Tresch's central organizing concept — 'the place in between' — spanning metaphysics,
    science, aesthetics, and religion; underpins 'freedom-in-connection' as opposed to either
    absolute collectivism or liberal individualism (p. 19).
    """
    french_term: str = "milieu"            # literally 'the place in between'
    philosophical_valence: str = "freedom-in-connection"  # neither pure collectivity nor isolated individual
    exemplar_device: str = "Leroux's pianotype"  # device that aimed to thread this needle

# ── Autonomy as Political Construction ────────────────────────────────────────

class SubjectKind(Enum):
    LIBERAL_INDIVIDUAL   = auto()  # paper: Enlightenment 'universal' autonomous self; built by erasing dependencies
    CORPORATIST_ARTISAN  = auto()  # paper: guild member with collective identity; the target of Vaucanson's looms
    ENSLAVED             = auto()  # paper: people explicitly denied autonomy; made the liberal subject possible
    WORKER               = auto()  # paper: formal wage worker; autonomy rhetorically granted but structurally denied

@dataclass
class ErasureStructure:
    """
    General schema for what must be made invisible for an 'autonomous' entity to appear —
    applies equally to machines (hidden labor in ghost factory) and persons (collective labor
    behind individual artisans and the Enlightenment liberal subject) (pp. 9–12, 16–18).
    """
    visible_actor:    str   # the entity credited with autonomous action
    erased_supports:  list[str]  # people, labor, infrastructure made invisible
    beneficiary:      str   # who profits from the illusion
    mechanism:        str   # how the erasure is accomplished

# ── Contemporary Continuity ────────────────────────────────────────────────────

@dataclass
class ModernGhostFactory:
    """
    Paper's contemporary parallels: Amazon Mechanical Turk, Berkeley delivery robots with
    remote operators in Colombia, Monticello dumbwaiters concealing enslaved labor (pp. 9–10).
    The same erasure structure persists from Vaucanson's 1745 loom to present-day AI systems.
    """
    system_name:      str
    apparent_autonomy: str            # what the system appears to do independently
    concealed_humans: list[str]       # remote operators, gig workers, enslaved people
    erasure_mechanism: str            # technical, geographic, cultural, or legal concealment

# ── Historiographic Critique ───────────────────────────────────────────────────

@dataclass
class HistoriographicErasure:
    """
    Paper's meta-argument: just as automata performed erasures on their audiences,
    the existing scholarship (Riskin, Voskuhl, Tresch) also performs erasures — focusing on
    agency, sentimentalism, or romanticism while omitting race, colonial labor, and the
    racialized construction of liberal individualism (pp. 4–7, 14–18).
    """
    scholar:      str
    book_title:   str
    illuminates:  str   # what the book reveals
    erases:       str   # what the book's frame obscures

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ghost_factory() -> None:
    # illustrates the Vaucanson 1745 ghost factory structure and its hidden labor
    labor = HiddenLabor(
        actors=["horse", "water wheel", "man", "eight-year-old child"],
        visible_to_audience=False,
    )
    factory = GhostFactory(
        machines=["weaving loom 1", "weaving loom 2", "weaving loom 3", "weaving loom 4"],
        visible_minder="lone girl",
        hidden_labor=labor,
        sanctioned=True,
    )
    assert not factory.hidden_labor.visible_to_audience  # erasure is constitutive of the illusion

def test_example_decalage() -> None:
    # illustrates Canguilhem's décalage — the temporal gap that makes autonomy appear possible
    coiled_spring = EnergyStorage(
        storage_medium="coiled spring",
        energy_source="human winding",
        decalage_seconds=3600.0,   # clockwork runs for an hour before rewinding
    )
    water_wheel = EnergyStorage(
        storage_medium="raised water",
        energy_source="natural flow / horse mill",
        decalage_seconds=None,     # continuous; no décalage — would require organic labor always visible
    )
    assert autonomy_illusion_possible(coiled_spring)
    assert not autonomy_illusion_possible(water_wheel)

def test_example_automaton_theater() -> None:
    # illustrates Jaquet-Droz automaton theater; received more pamphlet text than the three androids combined
    theater = AutomatonTheater(
        size_ft=(4.5, 4.5, 3.0),
        scene_description="Swiss mountain landscape: garden, mountain, shepherds, mill, rivulet, grottos",
        narrative_sequence=[
            "peasant emerges from cottage",
            "peasant mounts mule with grain sack",
            "peasant crosses bridge; dog barks",
            "peasant grinds grain at mill",
            "shepherd and shepherdess play duet",
            "peasant returns home with flour",
        ],
    )
    assert len(theater.narrative_sequence) > 0

def test_example_android_women() -> None:
    # the two music-playing women androids that Voskuhl analyzes (pp. 12–13)
    musicienne = Android(
        name="La musicienne",
        maker="Pierre & Henri-Louis Jaquet-Droz",
        year=1774,
        action="plays harpsichord",
        modeled_gender="woman",
        exhibited_city="London",
    )
    dulcimer = Android(
        name="La joueuse de tympanon",
        maker="David Roentgen & Peter Kinzing",
        year=1785,
        action="plays dulcimer",
        modeled_gender="woman",
        exhibited_city="Paris",
    )
    assert musicienne.year < dulcimer.year

def test_example_sanctioned_autonomy() -> None:
    # illustrates Basel inspection practice: only officially certified self-motion counts (p. 16)
    verdict = InspectionVerdict(
        device_description="itinerant mechanical spectacle with self-moving figures",
        inspector="Bernoulli family, University of Basel",
        verdict=AutonomyCertification.CERTIFIED,
        method_approved="clockwork springs; no hidden human operator",
    )
    assert verdict.verdict == AutonomyCertification.CERTIFIED

def test_example_erasure_structure() -> None:
    # the same schema applies to Monticello dumbwaiters and Amazon Mechanical Turk
    monticello = ErasureStructure(
        visible_actor="automated dumbwaiter",
        erased_supports=["enslaved people carrying food through hidden passages"],
        beneficiary="Thomas Jefferson and genteel dinner guests",
        mechanism="architectural concealment; social convention of not acknowledging enslaved labor",
    )
    mturk = ErasureStructure(
        visible_actor="AI image classification",
        erased_supports=["Mechanical Turk gig workers organizing training data"],
        beneficiary="Amazon / AI system customers",
        mechanism="platform abstraction; atomized, repetitive tasks disguised as computation",
    )
    assert monticello.erased_supports  # list is non-empty

def test_example_historiographic_erasure() -> None:
    # illustrates Jones-Imhotep's critique of three major automata histories
    riskin = HistoriographicErasure(
        scholar="Jessica Riskin",
        book_title="The Restless Clock",
        illuminates="centuries-long contest between brute and active mechanism; agency in machines",
        erases="race, colonial labor, racialized construction of liberal autonomy",
    )
    voskuhl = HistoriographicErasure(
        scholar="Adelheid Voskuhl",
        book_title="Androids in the Enlightenment",
        illuminates="material culture, artisanal labor, sentimental femininity of specific androids",
        erases="automaton theaters; non-white 'others'; racialized limits of Enlightenment autonomy",
    )
    tresch = HistoriographicErasure(
        scholar="John Tresch",
        book_title="The Romantic Machine",
        illuminates="mechanical romanticism; freedom-in-connection; cosmograms",
        erases="workers' actual experience; how romantic machines encoded racialized autonomy",
    )
    assert riskin.erases and voskuhl.erases and tresch.erases

def test_example_milieu_pianotype() -> None:
    # Leroux's pianotype as the material embodiment of 'freedom-in-connection'
    milieu = MilieuConcept()
    pianotype = CosmogramArtifact(
        creator="Pierre Leroux",
        artifact="pianotype (piano-key typesetting device)",
        claim_about_cosmos="collective ownership of tools weaves workers into community while preserving individual freedom",
        era=MachineEra.ROMANTIC,
    )
    assert milieu.philosophical_valence == "freedom-in-connection"
    assert pianotype.era == MachineEra.ROMANTIC

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Vaucanson's defecating duck mechanism — theatrical/spectacle aspect mentioned but
#            mechanical details not the paper's focus; better covered in Riskin's primary analysis
# uncovered: Leibniz's 'Unruhe' (restless clock balance wheel) etymology — philosophical metaphor,
#            not a data structure; code would not add insight beyond the inline note
# uncovered: Mathematical proof of mechanical philosophy arguments — pure historiographic
#            interpretation, no algorithmic structure to model
# uncovered: Canguilhem's full philosophy of organism — referenced as background; paper borrows
#            one concept (décalage); broader treatment would require separate paper
# uncovered: Saint-Simonian temple / Comte's calendar as cosmograms — briefly named as examples;
#            not analyzed in depth; stub in CosmogramArtifact is sufficient
# uncovered: Robert-Houdin soirées fantastiques staging details — theatrical history; no
#            data-structure insight over what AutomatonTheater captures
# uncovered: Racial contract (Charles Mills) — cited as framing; a philosophical/legal concept
#            unsuitable for type modeling
