"""
Cicero (55 BCE) — "De Oratore, Book II — memory passages (primary text)"
Passages: 2.74.299-300, 2.86.351-354, 2.87.357-358
English translation: Sutton (Loeb, 1967)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Key contributions modelled here:
- The method of loci (loci et imagines): locality-indexed associative memory
- The Simonides origin story: spatial position as identifier for otherwise indistinguishable items
- Locality requirements: salience, definition, moderate spacing
- Image requirements: vivid, active, distinctively marked
- The wax-tablet analogy: loci ≈ tablet, imagines ≈ letters
- Vision primacy: sight as the sharpest sense, underpinning the whole system
- Selective forgetting: Themistocles' inversion of the mnemonic offer
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterator, NamedTuple, Optional


# ── Locality (locus) ──────────────────────────────────────────────────────────

class LocalityClarity(Enum):
    """§358: loci must be 'clear and defined' (inlustribus explicatis)."""
    WELL_LIT         = auto()   # brightly illuminated space; the standard case
    MODERATELY_LIT   = auto()   # acceptable for practice
    DIM              = auto()   # discouraged — makes retrieval unreliable


@dataclass
class Locus:
    """
    A single memory station in the method of loci (§354: 'locos esse capiendos').

    Paper analogy: locus ≈ a portion of a wax writing tablet (§354).
    The loci must be arranged in a fixed sequence so that orderly traversal
    reproduces the order of stored content (§353: 'ordinem rerum locorum ordo conservaret').
    """
    index:        int                           # position in the sequence; traversal order
    label:        str                           # memorable name, e.g. "entrance hall", "atrium"
    clarity:      LocalityClarity = LocalityClarity.WELL_LIT
    image:        Optional["Image"] = None      # paper: imago / effigies deposited here (§354)

    # §358: 'modicis intervallis' — loci should be at moderate intervals, not too
    # close (confusion) nor too far apart (retrieval gaps). Represented as the
    # conceptual distance to the *next* locus in the sequence.
    interval_to_next: float = 1.0              # notional units; 1.0 = moderate


@dataclass
class MemoryPalace:
    """
    An ordered sequence of loci forming a navigable mental space (§354, §358).

    The practitioner mentally walks through a familiar building, depositing and
    retrieving images at each station. The building's fixed architecture enforces
    the orderly arrangement Simonides identified as the key to memory (§353).
    """
    name:  str
    loci:  list[Locus] = field(default_factory=list)

    def add_locus(self, label: str, clarity: LocalityClarity = LocalityClarity.WELL_LIT) -> Locus:
        """Append a new station; index is assigned by position."""
        loc = Locus(index=len(self.loci), label=label, clarity=clarity)
        self.loci.append(loc)
        return loc

    def walk(self) -> Iterator[Locus]:
        """Traverse loci in sequence — paper: mentally walk through the building."""
        yield from self.loci

    def retrieve_at(self, index: int) -> Optional["Image"]:
        """Return the image deposited at a given station, if any."""
        if 0 <= index < len(self.loci):
            return self.loci[index].image
        return None


# ── Image (imago) ─────────────────────────────────────────────────────────────

class ImageVividness(Enum):
    """
    §358: images must be 'effective and sharply outlined and distinctive'
    (agentibus acribus insignitis), capable of 'encountering and speedily penetrating the mind'.
    """
    STRIKING    = auto()   # active, unusual, emotionally charged — ideal
    ORDINARY    = auto()   # forgettable; will not reliably cue recall
    FAINT       = auto()   # effectively useless for mnemonic purposes


@dataclass
class Image:
    """
    A vivid mental picture deposited at a locus to stand for a fact (§354).

    Paper analogy: imago ≈ a letter written on the wax tablet (§354:
    'simulacris pro litteris uteremur').

    §357: Images work because vision is the keenest sense
    ('acerrumum autem ex omnibus nostris sensibus esse sensum videndi').
    Even non-visual content (words heard, abstract thoughts) is anchored
    by converting it into something eye-like — 'conformatio quaedam et imago et figura'.
    """
    content:   str              # what this image depicts or stands for
    vividness: ImageVividness = ImageVividness.STRIKING
    # §358: a single-word image can represent an entire sentence
    # ('unius verbi imagine totius sententiae informatio')
    compresses: str = ""        # the sentence or idea this image condenses


# ── Wax-tablet analogy ────────────────────────────────────────────────────────

class WaxTabletAnalogy(NamedTuple):
    """
    §354's explicit analogy, stated verbatim:
        'locis pro cera simulacris pro litteris uteremur'
        ('we shall employ the localities and images respectively as a wax
        writing tablet and the letters written on it')

    This is the paper's clearest structural claim: the method is an
    externally-ordered key-value store where loci are addresses and imagines
    are values, with order enforced by spatial sequence rather than by the
    content itself.
    """
    tablet_surface: str    # corresponds to: the full set of loci
    letters:        str    # corresponds to: the imagines deposited in them


TABLET_ANALOGY = WaxTabletAnalogy(
    tablet_surface = "ordered loci (localities)",
    letters        = "vivid images (imagines)",
)


# ── Vision primacy ────────────────────────────────────────────────────────────

class SensoryChannel(Enum):
    """
    §357: Cicero's hierarchy of senses for mnemonic encoding.
    Vision is ranked highest; hearing and abstract thought are secondary and
    must be converted into visual images to be reliably retained.
    """
    SIGHT    = auto()   # primary; 'acerrumum' (keenest) — §357
    HEARING  = auto()   # secondary; needs visual mediation
    THOUGHT  = auto()   # most abstract; also needs visual mediation


def encode_to_visual(content: str, channel: SensoryChannel) -> Image:
    """
    §357: 'perceptions received by the ears or by reflection can be most easily
    retained in the mind if they are also conveyed to our minds by the mediation
    of the eyes.'

    Non-visual input is re-encoded as a visual image before being deposited
    at a locus. Vision-native content bypasses this step.
    """
    if channel == SensoryChannel.SIGHT:
        return Image(content=content, vividness=ImageVividness.STRIKING)
    # heard or thought content: wrapped in a visual stand-in
    visual_stand_in = f"[visual image of: {content}]"  # paper: 'conformatio et imago et figura'
    return Image(content=visual_stand_in, vividness=ImageVividness.STRIKING)


# ── Locality requirements ─────────────────────────────────────────────────────

@dataclass
class LocalityRequirements:
    """
    §358: Cicero's explicit criteria for a well-formed set of loci.

    'one must employ a large number of localities which must be clear and defined
    and at moderate intervals apart'
    """
    count_adequate:      bool   # 'large number' — enough stations for the content
    clarity_adequate:   bool   # 'clear and defined' (inlustribus explicatis)
    intervals_moderate: bool   # 'at moderate intervals' (modicis intervallis)

    def is_valid(self) -> bool:
        return self.count_adequate and self.clarity_adequate and self.intervals_moderate


# ── Simonides origin story ────────────────────────────────────────────────────

@dataclass
class BanquetGuest:
    """
    §353: The Scopas banquet. After the roof collapsed and guests were crushed
    beyond recognition, Simonides identified each body by recalling the spatial
    position each person had occupied at table.

    This story is the empirical origin of the method: spatial order (ordinem)
    is the memory cue that survives when all visible distinguishing features are lost.
    """
    name:              str
    table_position:    int   # the only surviving identifier after the collapse (§353)
    is_identified:     bool = False


def identify_by_position(guests: list[BanquetGuest]) -> list[BanquetGuest]:
    """
    §353: Simonides uses spatial memory to identify each crushed guest.
    'Simonides was enabled by his recollection of the place in which each of them
    had been reclining at table to identify them for separate interment.'

    The function models the insight: position (locus) survives content loss.
    Identification works by retrieving the name stored at each position index.
    """
    position_map = {g.table_position: g for g in guests}
    identified = []
    for pos in sorted(position_map):
        guest = position_map[pos]
        guest.is_identified = True   # position alone is sufficient to name them
        identified.append(guest)
    return identified


# ── Selective forgetting ──────────────────────────────────────────────────────

class MnemonicOffer(NamedTuple):
    """
    §299: The unnamed teacher of mnemonics (ars memoriae) offered Themistocles
    the ability to remember everything. Themistocles rejected this in favor of
    selective forgetting — the ability to choose what not to retain.

    §351: Antony contrasts himself with Themistocles: unlike Themistocles, Antony
    prefers remembering to forgetting, and credits Simonides accordingly.

    This passage frames a fundamental tension in any memory system:
    total recall vs. controlled retention.
    """
    offered_capability: str    # 'remember everything' (omnia meminisset) — §299
    preferred_capability: str  # 'forget what he wanted' (oblivisci quae vellet) — §299


THEMISTOCLES_PREFERENCE = MnemonicOffer(
    offered_capability   = "remember everything that has been conveyed to the mind",
    preferred_capability = "forget selectively what one does not wish to retain",
)


# ── Full retrieval cycle ──────────────────────────────────────────────────────

def store(palace: MemoryPalace, locus_index: int, image: Image) -> None:
    """
    Deposit an image at a locus (§354: 'in iis locis collocanda').
    The locus must already exist in the palace; this does not create new stations.
    """
    palace.loci[locus_index].image = image


def retrieve(palace: MemoryPalace, locus_index: int) -> Optional[Image]:
    """
    Recall the image deposited at a locus (§354: 'rerum effigies notaret').
    The practitioner mentally walks to the station and observes the image waiting there.
    """
    return palace.retrieve_at(locus_index)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_store_and_retrieve() -> None:
    # Illustrates the full write-then-walk cycle: deposit an image, recover it by position
    palace = MemoryPalace(name="Forum Romanum")
    palace.add_locus("Temple steps")
    palace.add_locus("Rostra platform")
    palace.add_locus("Sacred Way arch")

    img = Image(
        content    = "a man in chains holding a tablet",   # vivid, active image
        vividness  = ImageVividness.STRIKING,
        compresses = "the defendant's guilt is documented",  # whole sentence → one image §358
    )
    store(palace, locus_index=1, image=img)

    recalled = retrieve(palace, locus_index=1)
    assert recalled is not None
    assert recalled.content == "a man in chains holding a tablet"


def test_example_banquet_identification() -> None:
    # Illustrates §353: position survives content loss; order is the recovery key
    guests = [
        BanquetGuest(name="Scopas",   table_position=0),
        BanquetGuest(name="Nicias",   table_position=1),
        BanquetGuest(name="Demetria", table_position=2),
    ]
    identified = identify_by_position(guests)
    assert all(g.is_identified for g in identified)
    assert [g.name for g in identified] == ["Scopas", "Nicias", "Demetria"]


def test_example_encode_heard_content() -> None:
    # Illustrates §357: auditory content is re-encoded visually before storage
    heard = "Antony's opening argument"
    image = encode_to_visual(heard, SensoryChannel.HEARING)
    assert "visual image of" in image.content   # confirms the mediation step


def test_example_wax_tablet_analogy() -> None:
    # Illustrates §354's explicit structural claim
    assert TABLET_ANALOGY.tablet_surface == "ordered loci (localities)"
    assert TABLET_ANALOGY.letters        == "vivid images (imagines)"


def test_example_locality_requirements() -> None:
    # Illustrates §358's three-part validity rule for a well-formed palace
    good  = LocalityRequirements(count_adequate=True,  clarity_adequate=True,  intervals_moderate=True)
    noisy = LocalityRequirements(count_adequate=True,  clarity_adequate=False, intervals_moderate=True)
    assert good.is_valid()  is True
    assert noisy.is_valid() is False


def test_example_themistocles_inversion() -> None:
    # Illustrates §299: the preference for selective forgetting over total recall
    assert "forget" in THEMISTOCLES_PREFERENCE.preferred_capability
    assert "remember everything" in THEMISTOCLES_PREFERENCE.offered_capability


def test_example_vision_primacy() -> None:
    # Illustrates §357: sight-native content is stored directly; other channels
    # are wrapped in a visual stand-in before storage
    visual_img   = encode_to_visual("triumphal arch", SensoryChannel.SIGHT)
    abstract_img = encode_to_visual("justice",        SensoryChannel.THOUGHT)
    assert "visual image of" not in visual_img.content
    assert "visual image of"     in abstract_img.content


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Simonides' poem to Castor and Pollux (§352) — narrative context only;
#            adds no structural claim about memory technique
# uncovered: Antony vs. Crassus comparison (§299-300, §351) — rhetorical framing;
#            the contrast between ordinary and exceptional memory capacity does not
#            add to the method's mechanics
# uncovered: word-level vs. sentence-level image granularity (§358) — Cicero
#            mentions inversion and alteration of word cases as image strategies,
#            but the details are too Latin-grammar-specific to model usefully in Python
# uncovered: practice and habit as the source of facility (§358: 'exercitatio dabit,
#            ex qua consuetudo gignitur') — a claim about acquisition, not structure;
#            code adds no insight here
