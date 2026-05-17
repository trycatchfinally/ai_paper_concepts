"""
Quintilian (c. 95 CE) — "Institutio Oratoria, Book XI, Chapter 2"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Quintilian's Book XI.2 is the most systematic ancient account of the art of memory
(ars memoriae). It describes the method of loci — spatially ordered storage of symbolic
images — and also addresses practical pedagogy: chunking, self-testing, sleep
consolidation, and when to memorize verbatim versus by structure only.

The text survives in the Loeb Classical Library translation (Butler, 1920), here via
the LacusCurtius project. The year is marked "undated" because Quintilian's original
date of composition is uncertain (c. 95 CE) and the primary text has no publication year.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── Core vocabulary ────────────────────────────────────────────────────────────

class ImageKind(Enum):
    THEMATIC  = auto()   # §19: symbol drawn from a domain — anchor (navigation), weapon (warfare)
    WORD_HOOK = auto()   # §30: a single word triggers recall of the passage; e.g. "anchor" → ship passage
    NAME_LINK = auto()   # §31: proper name recalled via a famous bearer — "Fabius" → the Cunctator

@dataclass
class Locus:
    """A single location in the memory palace.  §18–20: 'loci' (places)."""
    label:    str                    # e.g. "forecourt", "living-room", "bedroom"
    position: int                    # ordinal position along the tour path

@dataclass
class Imago:
    """A mnemonic image deposited at a locus.  §19–21: 'imagines' (symbols/images)."""
    kind:    ImageKind
    content: str                     # description of the symbol
    target:  str                     # the thought or word the image is meant to retrieve
    locus:   Locus

@dataclass
class MemoryPalace:
    """An ordered sequence of loci with deposited imagines.

    §18: 'some place of the largest possible extent … divided into rooms.'
    §20: 'these symbols are arranged … first in the forecourt … then in the living-room …'
    The key insight: spatial order encodes sequential order for free.
    """
    name:   str
    loci:   list[Locus]             = field(default_factory=list)
    images: list[Imago]             = field(default_factory=list)

    def deposit(self, image: Imago) -> None:
        """Place an image at its assigned locus.  §20: 'entrusted to … custodians'."""
        self.images.append(image)

    def retrieve_in_order(self) -> list[Imago]:
        """Walk loci in positional order and collect each deposited image.

        §20: 'as soon as the memory of the facts requires to be revived, all these
        places are visited in turn and the various deposits are demanded from their
        custodians.'
        """
        return sorted(self.images, key=lambda img: img.locus.position)


# ── Chunking model ─────────────────────────────────────────────────────────────

@dataclass
class SpeechChunk:
    """A learnable section of a prepared speech.  §27: learn piecemeal; sections
    should be neither too short (distraction) nor left as one overwhelming whole."""
    index:   int
    text:    str
    markers: list[str] = field(default_factory=list)
    # §28: 'indicate them by certain marks' to assist joining adjacent sections

@dataclass
class ChunkedSpeech:
    """A speech divided for incremental memorisation.  §27–28."""
    chunks:   list[SpeechChunk] = field(default_factory=list)

    def memorise_incrementally(self) -> list[SpeechChunk]:
        """Return chunks in order; caller handles repeated rehearsal.

        §41: begin with a small daily amount, add one line per day until
        'the amount we can attack will know no limits'.
        """
        return list(self.chunks)

    def join_sections(self) -> str:
        """§28: 'unite the various sections into a whole when we go over them in order.'"""
        return " ".join(c.text for c in sorted(self.chunks, key=lambda c: c.index))


# ── Self-testing vs. continuous reading ────────────────────────────────────────

class StudyMode(Enum):
    CONTINUOUS_READING = auto()   # §34: passes over hard passages at the same speed as easy ones
    SELF_TESTING       = auto()   # §35: concentrate effort on passages that slip; skip those already known
    QUIET_RECITATION   = auto()   # §33: 'voice subdued, rising scarcely above a murmur'; double channel

@dataclass
class StudySession:
    """Represents one rehearsal session.  §33–35."""
    mode:     StudyMode
    material: list[SpeechChunk]

    def review(self) -> list[SpeechChunk]:
        """Return the subset of chunks the study mode should revisit."""
        if self.mode is StudyMode.SELF_TESTING:
            # §35: only repeat passages 'which tend to slip from the memory'
            return [c for c in self.material if len(c.markers) > 0]
        # Other modes review everything
        return list(self.material)


# ── Sleep consolidation ─────────────────────────────────────────────────────────

@dataclass
class MemoryConsolidation:
    """Quintilian's empirical observation on overnight improvement.  §43.

    'Things which could not be recalled on the spot are easily co-ordinated
    the next day … time itself, which is generally accounted one of the causes
    of forgetfulness, [seems] to strengthen the memory.'

    Modern neuroscience calls this sleep-dependent memory consolidation.
    Quintilian had no mechanistic explanation; he records it as a 'curious fact'.
    """
    before_sleep: list[str]   # items that could not be recalled during the session
    after_sleep:  list[str]   # items successfully recalled the following day (empirical)


# ── Verbatim vs. structural memorisation ───────────────────────────────────────

class MemorizationStrategy(Enum):
    VERBATIM    = auto()   # §45: preferred when memory is reliable and time is ample
    STRUCTURAL  = auto()   # §48–49: safer for a weak memory; grasp facts and order, speak freely

@dataclass
class SpeakerProfile:
    """Maps a speaker's memory reliability to the recommended strategy.  §44–49."""
    name:        str
    reliable:    bool    # §44: 'abnormally rapid memory fails as a rule to last'
    time_ample:  bool

    @property
    def strategy(self) -> MemorizationStrategy:
        """§45: 'give me a reliable memory and plenty of time … I should prefer not
        to permit a single syllable to escape me'; §48: otherwise secure the facts
        and leave yourself free to speak as you will."""
        if self.reliable and self.time_ample:
            return MemorizationStrategy.VERBATIM
        return MemorizationStrategy.STRUCTURAL


# ── Name-retrieval via association chain ───────────────────────────────────────

@dataclass
class NameAnchor:
    """Recall a proper name by chaining to a famous or personally known bearer.  §30–31.

    §30: 'one idea suggests another … if we desire to remember the name Fabius,
    we should think of the famous Cunctator.'
    §31: Names with transparent etymology are easiest: Aper (boar), Ursus (bear),
    Naso (long-nose), Crispus (curly-haired).
    """
    target_name:  str              # the name to be recalled
    anchor_bearer: str             # the famous or memorable person with the same name
    etymology:    Optional[str]    # §31: Latin root, if the name is transparent


# ── Metrodorus variant: zodiac loci ────────────────────────────────────────────

@dataclass
class ZodiacMemorySystem:
    """Metrodorus of Scepsis's variant: 360 zodiac 'places'.  §22.

    Quintilian is sceptical ('vanity and boastfulness'), but documents it.
    Each of the twelve signs is subdivided into 30 compartments, yielding
    360 distinct loci drawn from the fixed mental map an astrologer holds
    of the celestial sphere.
    """
    SIGNS:        int = 12
    COMPARTMENTS_PER_SIGN: int = 30

    @property
    def total_loci(self) -> int:
        """§22: 'three hundred and sixty different localities'."""
        return self.SIGNS * self.COMPARTMENTS_PER_SIGN


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_memory_palace_tour() -> None:
    # illustrates §18–20: deposit images at ordered loci, then retrieve in sequence
    forecourt   = Locus(label="forecourt",   position=0)
    living_room = Locus(label="living-room", position=1)
    bedroom     = Locus(label="bedroom",     position=2)

    palace = MemoryPalace(name="Roman atrium house")
    palace.deposit(Imago(kind=ImageKind.THEMATIC, content="anchor",  target="opening navigation argument", locus=forecourt))
    palace.deposit(Imago(kind=ImageKind.THEMATIC, content="spear",   target="military precedent",          locus=bedroom))
    palace.deposit(Imago(kind=ImageKind.WORD_HOOK, content="scales", target="justice passage",             locus=living_room))

    ordered = palace.retrieve_in_order()
    assert ordered[0].locus.position == 0   # forecourt first
    assert ordered[1].locus.position == 1   # living-room second
    assert ordered[2].locus.position == 2   # bedroom third

def test_example_chunked_speech_memorisation() -> None:
    # illustrates §27–28: divide a long speech, mark hard passages, join in order
    speech = ChunkedSpeech(chunks=[
        SpeechChunk(index=0, text="Exordium…",     markers=[]),
        SpeechChunk(index=1, text="Narratio…",     markers=["slips"]),  # hard passage
        SpeechChunk(index=2, text="Peroratio…",    markers=[]),
    ])
    joined = speech.join_sections()
    assert joined.startswith("Exordium")

def test_example_self_testing_targets_weak_chunks() -> None:
    # illustrates §35: self-testing focuses rehearsal on passages that slip
    chunks = [
        SpeechChunk(index=0, text="easy",   markers=[]),
        SpeechChunk(index=1, text="tricky", markers=["slips"]),
    ]
    session = StudySession(mode=StudyMode.SELF_TESTING, material=chunks)
    to_review = session.review()
    assert len(to_review) == 1
    assert to_review[0].text == "tricky"

def test_example_speaker_strategy_selection() -> None:
    # illustrates §45–48: reliable + time → verbatim; otherwise → structural
    expert  = SpeakerProfile(name="Hortensius",  reliable=True,  time_ample=True)
    novice  = SpeakerProfile(name="student",     reliable=False, time_ample=False)
    assert expert.strategy  is MemorizationStrategy.VERBATIM
    assert novice.strategy  is MemorizationStrategy.STRUCTURAL

def test_example_name_anchor_chain() -> None:
    # illustrates §30–31: recall "Fabius" via the famous Cunctator
    anchor = NameAnchor(
        target_name="Fabius",
        anchor_bearer="Fabius Maximus Cunctator",
        etymology=None,
    )
    opaque = NameAnchor(
        target_name="Aper",
        anchor_bearer="Aper of Cologne",
        etymology="boar (Latin: aper)",     # §31: transparent animal name
    )
    assert anchor.anchor_bearer.startswith("Fabius")
    assert opaque.etymology is not None

def test_example_zodiac_loci_count() -> None:
    # illustrates §22: Metrodorus's 360-loci system via the 12 zodiac signs × 30
    system = ZodiacMemorySystem()
    assert system.total_loci == 360

def test_example_verbatim_vs_structural_tradeoff() -> None:
    # illustrates §46–47: verbatim gives the impression of improvisation;
    # structural gives safety when memory is uncertain
    for reliable, time_ample, expected in [
        (True,  True,  MemorizationStrategy.VERBATIM),
        (True,  False, MemorizationStrategy.STRUCTURAL),
        (False, True,  MemorizationStrategy.STRUCTURAL),
        (False, False, MemorizationStrategy.STRUCTURAL),
    ]:
        profile = SpeakerProfile(name="orator", reliable=reliable, time_ample=time_ample)
        assert profile.strategy is expected

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Simonides myth (§11–16) — narrative background for the invention of the
#            art of memory; purely textual, no data structure to model
# uncovered: Plato's critique of writing (§9) — philosophical aside citing Phaedrus 275A;
#            the argument is prose, not an algorithm
# uncovered: sleep as physiological rest vs. consolidation (§43) — Quintilian proposes
#            two hypotheses but has no theory to encode; modern neuroscience handles this
# uncovered: extempore look-ahead mechanism (§3) — 'while we are saying one thing,
#            we must be considering something else'; fascinating observation but there is
#            no algorithmic structure to model beyond noting the dual-stream metaphor
# uncovered: Scaevola draughts anecdote (§38) — illustrative story about retrospective
#            move-order recall; story only, no structure
# uncovered: Themistocles / Mithridates / Cyrus exempla (§50–51) — historical
#            demonstrations of memory capacity; anecdotal, no model
