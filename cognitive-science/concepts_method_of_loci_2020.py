"""
Nigel J.T. Thomas (2020) — "Ancient Imagery Mnemonics"
Stanford Encyclopedia of Philosophy, Summer 2020 Edition.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Iterator

# ── Core vocabulary ────────────────────────────────────────────────────────────

# paper: locus (pl. loci) — a fixed, memorable landmark in a spatial journey
@dataclass
class Locus:
    position: int          # ordinal index along the predetermined route
    description: str       # architectural feature, e.g. "niche", "window", "column"

# paper: mnemonic image — an object placed at a locus to stand for the thing to remember
@dataclass
class MnemonicImage:
    symbol: str            # the vivid, often striking object (e.g. "sword" → battle)
    referent: str          # the idea or speech-point it encodes

# paper: locus + image together form the atomic storage unit of the method
@dataclass
class PlacedImage:
    locus: Locus
    image: MnemonicImage

# ── Memory space ───────────────────────────────────────────────────────────────

# paper: architectural space — the familiar building committed to memory in advance;
# in the full method this becomes a Memory Theater or Memory Palace (medieval/Renaissance)
@dataclass
class MemorySpace:
    name: str                              # e.g. "interior of the temple"
    route: list[Locus] = field(default_factory=list)
    placements: list[PlacedImage] = field(default_factory=list)

    def place(self, locus: Locus, image: MnemonicImage) -> None:
        # paper: "store those images in the places" (Cicero, De Oratore II.lxxxvi)
        # order of placement mirrors the intended recall order
        self.placements.append(PlacedImage(locus=locus, image=image))

    def walk(self) -> Iterator[PlacedImage]:
        # paper: "imagining moving around the space along a predetermined route"
        # yields placed images in locus-position order, preserving sequence
        for p in sorted(self.placements, key=lambda x: x.locus.position):
            yield p

# ── Encoding ───────────────────────────────────────────────────────────────────

# paper: wax tablet analogy — Cicero compares loci to the tablet, images to the letters
# "we shall employ the places and images respectively as a wax writing-tablet and the
#  letters written on it" (De Oratore II.lxxxvi)
@dataclass
class WaxTabletAnalogy:
    loci: str  = "places"   # the stable substrate (the tablet itself)
    images: str = "images"  # the transient inscription (the letters written on it)

# ── Retrieval ──────────────────────────────────────────────────────────────────

def recall_in_order(space: MemorySpace) -> list[str]:
    # paper: retrieval by mentally traversing the route and "seeing" each image in turn
    # preserves order because locus positions were assigned during encoding
    return [p.image.referent for p in space.walk()]

# ── Simonides origin story ─────────────────────────────────────────────────────

# paper: Simonides of Ceos (c.556–c.468 BCE) — credited as discoverer of the method;
# legend recorded by Cicero (106–43 BCE) in De Oratore, Book II
@dataclass
class SimonidesBanquetStory:
    """The foundational legend explaining how the method of loci was discovered."""
    poet: str   = "Simonides of Ceos"
    source: str = "Cicero, De Oratore II.lxxxvi (106-43 BCE)"

    # The insight: remembered seating positions → body identification after roof collapse.
    # key inference: spatial order in a visual memory image preserves identity of objects.
    insight: str = (
        "A visual memory image of a spatial scene preserves the identity and "
        "order of objects via their remembered positions."
    )

# ── Evolution of the technique ────────────────────────────────────────────────

# paper: three historical phases of the method's complexity
@dataclass
class MethodPhase:
    era: str
    space_type: str          # "familiar architectural space" vs. "imaginary palace"
    image_system: str        # "ad hoc objects" vs. "predetermined symbolic system"
    symbolic_layer: str      # additional layer of meaning (occult, spiritual, etc.)

CLASSICAL_PHASE = MethodPhase(
    era="Classical (Cicero, Quintilian, c.35–c.95 CE)",
    space_type="familiar architectural space (e.g. interior of a temple)",
    image_system="ad hoc objects chosen by the orator",
    symbolic_layer="none required",
)

MEDIEVAL_RENAISSANCE_PHASE = MethodPhase(
    era="Medieval and Renaissance",
    space_type="specially learned imaginary Memory Theaters or Memory Palaces",
    image_system="complex predetermined symbolic images",
    symbolic_layer="often occult or spiritual significance",
)

# paper: modern experimental validation (Ross & Lawrence 1968; Maguire et al. 2003)
# shows even simple forms of the method are highly effective — complexity is optional
MODERN_VALIDATION_NOTE = (
    "Experimental studies confirm that simple, easily learned versions of the method "
    "of loci are highly effective (Ross & Lawrence, 1968; Maguire et al., 2003). "
    "Elaborate medieval complexity is not required for mnemonic efficacy."
)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_basic_encoding_and_recall() -> None:
    # illustrates: placing mnemonic images at loci, then retrieving in spatial order
    temple = MemorySpace(name="Temple of Apollo")

    niche  = Locus(position=0, description="entrance niche")
    window = Locus(position=1, description="south window")
    column = Locus(position=2, description="central column")

    temple.route = [niche, window, column]

    # paper: "a sword to represent battle" is Cicero's own example object
    temple.place(niche,  MnemonicImage(symbol="sword",   referent="point: the battle"))
    temple.place(window, MnemonicImage(symbol="scales",  referent="point: the verdict"))
    temple.place(column, MnemonicImage(symbol="laurel",  referent="point: the triumph"))

    ordered_points = recall_in_order(temple)
    assert ordered_points == ["point: the battle", "point: the verdict", "point: the triumph"]

def test_example_simonides_spatial_identity_principle() -> None:
    # illustrates: the core insight from the banquet legend —
    # spatial position in a remembered scene is sufficient to re-identify an occupant
    seating: dict[str, str] = {
        "left of host":  "guest A",
        "right of host": "guest B",
        "end of table":  "guest C",
    }
    # After the roof collapse the orator recalls who sat where, identifying the corpses.
    # The principle: position is a stable key even when the object (person) is unrecognisable.
    identified = {seat: name for seat, name in seating.items()}
    assert identified["left of host"] == "guest A"

def test_example_wax_tablet_analogy() -> None:
    # illustrates: Cicero's explicit analogy connecting the method to writing
    analogy = WaxTabletAnalogy()
    assert analogy.loci  == "places"   # substrate — stable, reusable
    assert analogy.images == "images"  # inscription — changeable per occasion

def test_example_phase_complexity_comparison() -> None:
    # illustrates: the method grew from simple ad-hoc objects to elaborate symbolic systems
    assert "familiar" in CLASSICAL_PHASE.space_type
    assert "imaginary" in MEDIEVAL_RENAISSANCE_PHASE.space_type
    # medieval layer adds occult/spiritual meaning absent from the classical form
    assert "occult" in MEDIEVAL_RENAISSANCE_PHASE.symbolic_layer

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: broader "Mental Imagery" entry (SEP main article §4.2) — this file covers
#            only the supplement; the main entry's experimental review of mnemonic
#            effectiveness is not modelled here
# uncovered: specific imagery techniques beyond method of loci (keyword images, pegword
#            systems, etc.) — the article only mentions them in passing as "related
#            imagery based techniques"
# uncovered: historical influence thesis (Yates 1966, Carruthers 1990/1998, Rossi 2000)
#            — the claim that the method shaped Western intellectual tradition is
#            historiographical argument, not an algorithm; code adds no insight
# uncovered: spiritual/occult image systems of Memory Palaces — the article notes their
#            existence but does not describe the systems; no structure to model
