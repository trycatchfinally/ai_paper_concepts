"""
Truitt (2012) — "Celestial Divination and Arabic Science in Twelfth-Century England:
The History of Gerbert of Aurillac's Talking Head"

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


# ── Knowledge taxonomy: permitted vs. forbidden ────────────────────────────────

class KnowledgeDomain(Enum):
    """Paper's distinction between licit and illicit knowledge (pp. 202–203)."""
    QUADRIVIUM        = auto()   # arithmetic, music, geometry, astronomy — licit
    ASTRAL_SCIENCE    = auto()   # celestial observation and prediction — licit but contested
    NECROMANCY        = auto()   # summoning spirits from hell — forbidden
    AUGURY            = auto()   # divination via birds, animal parts — forbidden
    CELESTIAL_DIVINATION = auto() # prediction from planetary positions — morally ambiguous

    @property
    def is_licit(self) -> bool:
        """William of Malmesbury's implicit categorisation (p. 203)."""
        return self in {
            KnowledgeDomain.QUADRIVIUM,
            KnowledgeDomain.ASTRAL_SCIENCE,
        }


# ── Source taxonomy: how medieval chroniclers categorised knowledge provenance –

class KnowledgeSource(Enum):
    """Origin framing used by twelfth-century writers (§§ Gerbert legend, p. 205)."""
    LATIN_CLASSICAL   = auto()   # e.g. Pliny, Macrobius, Martianus Capella
    ARABIC_TRANSLATED = auto()   # texts via al-Andalus; Alchandreana corpus
    DIABOLICAL_PACT   = auto()   # Beno's framing: demonic origin (p. 209)
    ASTRAL_OBSERVATION= auto()   # William's framing: empirical stellar observation (p. 219)


# ── The Alchandreana corpus ─────────────────────────────────────────────────────

@dataclass
class AstrologicalCorpus:
    """
    The Alchandreana — a Latin corpus of Arabic astral texts first circulating
    together in the tenth century (p. 214).
    """
    name: str                          # "Alchandreana"
    earliest_ms: str                   # Paris, BnF, MS Lat. 17868 — fourth quarter 10th c.
    content_types: list[str]           # natal, elective, judicial divination; zodiacal tables
    linked_instrument: str             # astrolabe texts often appear alongside (p. 214)

    # paper: Gerbert requested the Liber Alhandrei de astrologia from Lupitus of Barcelona in 984
    # (p. 214, citing Havet ep. 24 and Juste, Alchandreana, 250–53)


ALCHANDREANA = AstrologicalCorpus(
    name              = "Alchandreana",
    earliest_ms       = "Paris, BnF, MS Lat. 17868 (c. 975–1000)",
    content_types     = [
        "natal astrology",
        "elective astrology",
        "judicial astrology",
        "zodiacal characteristics",
        "planetary tables",
    ],
    linked_instrument = "astrolabe",
)


# ── The quadrivium ─────────────────────────────────────────────────────────────

QUADRIVIUM: list[str] = [
    "arithmetic",    # numerals, abacus — Gerbert taught Arabic numerals (p. 206)
    "music",
    "geometry",
    "astronomy",     # paper: includes prediction; astral science (mathesis) (p. 203)
]

TRIVIUM: list[str] = ["grammar", "rhetoric", "dialectic"]


# ── Chronological reputation model ─────────────────────────────────────────────

class GerbertReputation(Enum):
    """
    The paper's central thesis is a temporal shift in how Gerbert was characterised
    across roughly one century (pp. 204–210).
    """
    LAUDED_SCHOLAR   = auto()   # during lifetime and immediately after death (Richer, ca. 998)
    DIABOLIST        = auto()   # Beno's polemic ca. 1085; Investiture Controversy polemics
    ASTRAL_MAGE      = auto()   # William of Malmesbury ca. 1125: celestial, not demonic

    @property
    def primary_source(self) -> str:
        sources = {
            GerbertReputation.LAUDED_SCHOLAR: "Richer of Reims, Historiarum (ca. 998)",
            GerbertReputation.DIABOLIST:      "Beno, Contra Gregorium VII (ca. 1085)",
            GerbertReputation.ASTRAL_MAGE:    "William of Malmesbury, Gesta regum anglorum (ca. 1125)",
        }
        return sources[self]


# ── Oracular automaton ─────────────────────────────────────────────────────────

@dataclass
class OracularHead:
    """
    Gerbert's prophetic brass head — the central artifact of the legend.
    Described by William as a product of astral science, not demonic pact (p. 219).
    """
    creator: str                       # "Gerbert of Aurillac"
    construction_method: str           # paper: "certa inspectione siderum" (p. 219)
    planetary_condition: str           # cast when all planets were beginning their paths again
    answer_mode: str                   # binary: yes/no only (p. 56 / §GRA 2.172)
    animation_source: KnowledgeSource  # William's framing: ASTRAL_OBSERVATION (not DIABOLICAL_PACT)

    # paper: John of Salisbury (Policraticus, 1154) condemned the idea of such a statue
    # as receiving "the spirit of life at the nod of the stars" (p. 221)


GERBERT_HEAD = OracularHead(
    creator             = "Gerbert of Aurillac (Pope Sylvester II, 999–1003)",
    construction_method = "certa inspectione siderum (careful observation of the stars)",
    planetary_condition = "omnes planetae cursus suos incipientes (all planets beginning their paths)",
    answer_mode         = "binary yes/no response to direct questions",
    animation_source    = KnowledgeSource.ASTRAL_OBSERVATION,
)


# ── Transmission network ───────────────────────────────────────────────────────

@dataclass
class ScholarNode:
    """A node in the knowledge-transmission network traced by Truitt (pp. 205–217)."""
    name: str
    dates: str
    location: str
    role: str
    known_for: list[str]
    connections: list[str]             # names of connected scholars


TRANSMISSION_NETWORK: list[ScholarNode] = [
    ScholarNode(
        name        = "Gerbert of Aurillac",
        dates       = "c. 940–1003",
        location    = "Aurillac → Vic/Barcelona → Reims → Bobbio → Rome",
        role        = "monk, scholar, Pope Sylvester II",
        known_for   = ["abacus", "armillary sphere", "astrolabe", "Alchandreana interest"],
        connections = ["Atto of Vic", "Lupitus of Barcelona", "Richer of Reims"],
    ),
    ScholarNode(
        name        = "Atto of Vic",
        dates       = "fl. 967–970",
        location    = "Vic, Catalonia (Spanish March)",
        role        = "bishop, patron",
        known_for   = ["quadrivium teaching", "Córdoba diplomatic contacts"],
        connections = ["Gerbert of Aurillac"],
    ),
    ScholarNode(
        name        = "Walcher of Great Malvern",
        dates       = "fl. 1092–1120",
        location    = "Great Malvern, England",
        role        = "prior, astronomer",
        known_for   = ["astrolabe observation", "lunar eclipse timing 1092", "lunar tables"],
        connections = ["Peter Alfonsi", "Gerard of Hereford", "William of Malmesbury"],
    ),
    ScholarNode(
        name        = "Peter Alfonsi",
        dates       = "1062–1110",
        location    = "Spain → England",
        role        = "convert, natural philosopher, physician",
        known_for   = ["al-Khwarizmi astronomical tables translation"],
        connections = ["Walcher of Great Malvern"],
    ),
    ScholarNode(
        name        = "Adelard of Bath",
        dates       = "c. 1080–1150",
        location    = "Bath → Dar al-Islam → England",
        role        = "scholar, translator",
        known_for   = ["Arabic astral science translations", "talisman texts"],
        connections = ["Gerard of Hereford"],
    ),
    ScholarNode(
        name        = "William of Malmesbury",
        dates       = "c. 1090–1143",
        location    = "Malmesbury Abbey, West Country England",
        role        = "monk, historian",
        known_for   = ["Gesta regum anglorum (ca. 1125)", "astral framing of Gerbert legend"],
        connections = ["Walcher of Great Malvern"],
    ),
]


# ── Investiture Controversy as engine of legend growth ─────────────────────────

@dataclass
class PolemicalContext:
    """
    The political struggle that catalysed Gerbert's demonisation (pp. 209–211).
    paper: ca. 1073–1122, reformers vs. Holy Roman Emperor over Church appointments.
    """
    conflict: str                  # "Investiture Controversy"
    imperial_partisan: str         # Beno (ca. 1085) — first to ascribe demonic pact to Gerbert
    reformist_pope: str            # Gregory VII (Hildebrand)
    rhetorical_move: str           # delegitimise papal reform by tracing it to necromantic pope
    affected_reputations: list[str]  # both Gerbert and Gregory VII tarred as necromancers


INVESTITURE_CONTEXT = PolemicalContext(
    conflict              = "Investiture Controversy (c. 1073–1122)",
    imperial_partisan     = "Beno, cardinal (ca. 1085)",
    reformist_pope        = "Gregory VII (Hildebrand)",
    rhetorical_move       = (
        "Trace current pope's legitimacy through a chain of sorcerers back to Gerbert; "
        "associating Hildebrand with necromantic lineage from Gerbert discredits reform papacy"
    ),
    affected_reputations  = ["Gerbert of Aurillac", "Gregory VII"],
)


# ── Divination typology ────────────────────────────────────────────────────────

@dataclass
class DivinationMethod:
    """Taxonomy of predictive practices discussed in the paper (pp. 202–203, 212–216)."""
    name: str
    latin_term: Optional[str]
    medium: str
    licit_in_augustine: bool     # Augustine, De doctrina Christiana 2.20–22 (p. 215)
    licit_in_william: bool       # William of Malmesbury's implicit assessment (p. 203)


DIVINATION_METHODS: list[DivinationMethod] = [
    DivinationMethod(
        name               = "Celestial divination",
        latin_term         = "mathesis / astronodia",
        medium             = "planetary positions, stellar observation",
        licit_in_augustine = False,   # "must be classed among contracts made with devils" (p. 215)
        licit_in_william   = True,    # linked to quadrivium; William does not condemn it (p. 203)
    ),
    DivinationMethod(
        name               = "Necromancy",
        latin_term         = "nigromantia",
        medium             = "summoning spirits from hell",
        licit_in_augustine = False,
        licit_in_william   = False,
    ),
    DivinationMethod(
        name               = "Augury",
        latin_term         = "auguria",
        medium             = "song and flight of birds, animal parts",
        licit_in_augustine = False,
        licit_in_william   = False,
    ),
    DivinationMethod(
        name               = "Computus",
        latin_term         = "computus",
        medium             = "celestial cycles for liturgical calendar reckoning",
        licit_in_augustine = True,    # timekeeping not condemned (p. 215)
        licit_in_william   = True,
    ),
    DivinationMethod(
        name               = "Horoscopic astrology",
        latin_term         = "genethliaci / mathematici",
        medium             = "birth horoscopes, natal charts",
        licit_in_augustine = False,   # Jacob/Esau argument (p. 215–216)
        licit_in_william   = False,   # implied problematic but distinct from augury
    ),
]


# ── Astronomical instruments mentioned ─────────────────────────────────────────

@dataclass
class AstronomicalInstrument:
    """Physical instruments in the paper's account of medieval astral practice."""
    name: str
    latin_term: str
    purpose: str
    gerbert_connection: str          # how Gerbert is linked to this instrument


INSTRUMENTS: list[AstronomicalInstrument] = [
    AstronomicalInstrument(
        name               = "Armillary sphere",
        latin_term         = "sphaera",
        purpose            = "model of celestial spheres; teaching aid",
        gerbert_connection = "Gerbert built several types; possibly first in northern Europe (p. 206)",
    ),
    AstronomicalInstrument(
        name               = "Astrolabe",
        latin_term         = "astrolabium",
        purpose            = "measuring stellar altitudes; time and position calculation",
        gerbert_connection = "Gerbert 'conquered Ptolemy' in astrolabe knowledge (p. 202); wrote treatise",
    ),
    AstronomicalInstrument(
        name               = "Abacus",
        latin_term         = "abacus",
        purpose            = "arithmetic calculation using Arabic numeral conventions",
        gerbert_connection = "William: Gerbert 'first to snatch the abacus from the Saracens' (p. 102)",
    ),
    AstronomicalInstrument(
        name               = "Orologium",
        latin_term         = "orologium",
        purpose            = "astronomical timekeeping instrument (not a mechanical clock)",
        gerbert_connection = (
            "Gerbert made an orologium at Reims and at Magdeburg; "
            "positioned by observing the pole star through a tube (p. 207)"
        ),
    ),
]


# ── Epistemological shift model ─────────────────────────────────────────────────

@dataclass
class EpistemicShift:
    """
    The paper's central argument: William of Malmesbury represents a phase transition
    in how celestial divination was legitimated in Latin Europe (pp. 198–199, 220–221).
    """
    before: str        # demonic frame: divination requires diabolical contract (Beno, ca. 1085)
    after: str         # astral frame: divination can result from quadrivium expertise (William, ca. 1125)
    mechanism: str     # Arabic text transmission through al-Andalus and Catalonia
    locus: str         # West Country England; cathedral and monastic schools
    duration_years: int  # roughly 40 years between Beno and William


WILLIAM_SHIFT = EpistemicShift(
    before         = (
        "Foreknowledge requires demonic pact; prophetic automata are products of "
        "necromancy and diabolical magic (Beno, Sigebert of Gembloux)"
    ),
    after          = (
        "Foreknowledge can arise from mastery of astral science; prophetic automata "
        "are products of careful celestial observation and quadrivium expertise (William)"
    ),
    mechanism      = (
        "Arabic texts on astral science (Alchandreana, al-Khwarizmi tables, Ptolemy, "
        "Firmicus Mathesis) translated and circulated via al-Andalus, Barcelona, and "
        "the English West Country scholar network"
    ),
    locus          = "West Country England (Malmesbury, Great Malvern, Hereford, Bath)",
    duration_years = 40,
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_knowledge_classification() -> None:
    # Illustrates the paper's licit/illicit boundary: quadrivium is permitted,
    # necromancy and augury are forbidden, celestial divination is contested
    permitted   = [d for d in KnowledgeDomain if d.is_licit]
    forbidden   = [d for d in KnowledgeDomain if not d.is_licit]
    assert KnowledgeDomain.QUADRIVIUM in permitted
    assert KnowledgeDomain.NECROMANCY in forbidden
    # celestial divination is NOT flagged as simply licit — it is morally ambiguous
    assert not KnowledgeDomain.CELESTIAL_DIVINATION.is_licit


def test_example_reputation_trajectory() -> None:
    # The paper traces three distinct reputational phases over ~125 years
    phases = list(GerbertReputation)
    assert phases[0] == GerbertReputation.LAUDED_SCHOLAR   # Richer, ca. 998
    assert phases[1] == GerbertReputation.DIABOLIST        # Beno, ca. 1085
    assert phases[2] == GerbertReputation.ASTRAL_MAGE      # William, ca. 1125
    assert "William" in GerbertReputation.ASTRAL_MAGE.primary_source


def test_example_oracular_head_framing() -> None:
    # Core claim: William frames Gerbert's head through astral science, not demonic pact
    head = GERBERT_HEAD
    assert head.animation_source == KnowledgeSource.ASTRAL_OBSERVATION
    assert "certa inspectione" in head.construction_method   # William's exact phrase


def test_example_alchandreana_corpus() -> None:
    # The Alchandreana is the vehicle by which Arabic predictive astrology entered
    # the Latin West in the tenth century; Gerbert sought a copy in 984 (p. 214)
    assert "natal astrology" in ALCHANDREANA.content_types
    assert ALCHANDREANA.linked_instrument == "astrolabe"
    assert "10" in ALCHANDREANA.earliest_ms   # tenth century


def test_example_william_epistemic_shift() -> None:
    # Demonstrate that the shift is from demonic to astral framing, not from
    # condemnation to endorsement — celestial divination remains morally fraught
    shift = WILLIAM_SHIFT
    assert "necromancy" in shift.before.lower()
    assert "celestial observation" in shift.after.lower()
    assert "Alchandreana" in shift.mechanism


def test_example_augustine_vs_william_on_divination() -> None:
    # Augustine condemned celestial divination; William implicitly accepted it
    celestial = next(d for d in DIVINATION_METHODS if d.name == "Celestial divination")
    assert not celestial.licit_in_augustine
    assert celestial.licit_in_william   # William does not condemn it the way Beno does


def test_example_transmission_network_coverage() -> None:
    # The West Country network is central to the paper; verify key nodes are modelled
    names = {n.name for n in TRANSMISSION_NETWORK}
    assert "Gerbert of Aurillac" in names
    assert "Walcher of Great Malvern" in names
    assert "William of Malmesbury" in names
    assert "Adelard of Bath" in names


def test_example_instruments() -> None:
    # Four instruments are central to Gerbert's story and the astral science tradition
    instrument_names = {i.name for i in INSTRUMENTS}
    assert "Astrolabe" in instrument_names
    assert "Orologium" in instrument_names   # orologium ≠ mechanical clock


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Bede's De temporum ratione — computation of Easter date; tangential to
#            the automaton/divination argument; would need a separate computus model
# uncovered: Precession of the equinoxes / Great Year — mathematical astronomy;
#            code representation wouldn't add insight beyond the prose summary (p. 1019)
# uncovered: Full manuscript stemma for the Alchandreana — codicological detail;
#            better represented by Juste's study than by typed Python structures
# uncovered: Investiture Controversy political timeline — purely historical narrative;
#            the PolemicalContext dataclass captures the relevant causal structure
# uncovered: John of Salisbury's Policraticus condemnation — brief coda (p. 221);
#            adequately noted in GERBERT_HEAD dataclass docstring
