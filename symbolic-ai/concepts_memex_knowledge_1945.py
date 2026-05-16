"""
Vannevar Bush (1945) — "As We May Think"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Core Problem ──────────────────────────────────────────────────────────────
# Bush's central thesis: the "growing mountain of research" is inaccessible
# because retrieval is strictly hierarchical (indices, classification).
# Human memory, by contrast, operates by association — "the human mind ... operates
# by association. With one item in its grasp, it snaps instantly to the next."

# ── The Memex ─────────────────────────────────────────────────────────────────

@dataclass
class MemexRecord:
    """A single item stored in the memex — microfilm frame + metadata."""
    content:  str                        # compressed microfilm record (§2)
    title:    str
    tags:     list[str] = field(default_factory=list)

@dataclass
class Trail:
    """
    A named associative trail through the memex corpus.

    Paper: "It is exactly as though the physical items had been gathered
    together from widely separated sources and bound together to form a
    new book. It is more than this, for any item can be joined into
    numerous trails." (§7)

    This is Bush's key invention: persistent, named, shareable chains of
    associations — the conceptual ancestor of the hyperlink.
    """
    name:    str
    items:   list[MemexRecord] = field(default_factory=list)
    # Each step in the trail is associated via the user pressing a key;
    # both records' codes are stamped in the margins.
    notes:   list[str] = field(default_factory=list)   # margin annotations

@dataclass
class Memex:
    """
    The memex device: a desk with microfilm storage, twin screens, and
    a keyboard for creating associative trails.

    Paper: "a device in which an individual stores all his books, records,
    and communications, and which is mechanized so that it may be consulted
    with exceeding speed and flexibility." (§6)
    """
    corpus: dict[str, MemexRecord] = field(default_factory=dict)
    trails: dict[str, Trail]       = field(default_factory=dict)

    def add_record(self, key: str, record: MemexRecord) -> None:
        self.corpus[key] = record

    def create_trail(self, name: str) -> Trail:
        """User names the trail and begins threading items into it."""
        trail = Trail(name=name)
        self.trails[name] = trail
        return trail

    def extend_trail(self, trail_name: str, key: str, note: str = "") -> None:
        """
        Associative indexing: user presses a key to join the current item
        to the last item on the trail.  Both codes are stamped in their
        margins (§7).
        """
        trail = self.trails[trail_name]
        record = self.corpus[key]
        trail.items.append(record)
        if note:
            trail.notes.append(note)

    def lookup(self, key: str) -> Optional[MemexRecord]:
        return self.corpus.get(key)

# ── Associative vs. Hierarchical Indexing ─────────────────────────────────────

@dataclass
class HierarchicalIndex:
    """
    The old model Bush criticises: items are stored under a single
    classification path, forcing the user to know the class in advance.
    Paper: "our ineptitude in getting at the record is largely caused by
    the artificiality of systems of indexing." (§6)
    """
    tree: dict[str, "HierarchicalIndex | list[MemexRecord]"] = field(
        default_factory=dict
    )

# Contrast: Memex trails allow one item to belong to many trails
# simultaneously, mirroring associative memory. No item is "filed" in one
# place.

# ── Information Compression ───────────────────────────────────────────────────

@dataclass
class MicrofilmStore:
    """
    Bush's projection: microfilm reduces bulk by factor 10,000.
    The Encyclopaedia Britannica → matchbox volume (§2).
    Compression alone is insufficient without rapid retrieval.
    """
    compression_factor: float   # e.g. 10_000 for 100x linear reduction
    items: list[MemexRecord] = field(default_factory=list)

    def storage_size_relative(self) -> float:
        """Fraction of original bulk after compression."""
        return 1.0 / self.compression_factor

# ── Record-Making Futures ─────────────────────────────────────────────────────
# Bush catalogues future technologies for continuous capture (§3):
# - head-mounted walnut-sized camera, universal focus, dry photography
# - Vocoder + stenotype → speech-to-type machine
# - dry photography via diazo dyes; facsimile transmission

@dataclass
class HeadCamera:
    """
    Speculative wearable capture device (§3).
    Film size 3mm square; photocell auto-exposure; 100-frame capacity.
    Shutter triggered by finger-cord; viewfinder square in glasses lens.
    """
    film_frames_remaining: int = 100
    resolution_mm:          float = 3.0   # square frame side in mm

    def snap(self) -> bool:
        """Returns True if picture was taken, False if film exhausted."""
        if self.film_frames_remaining > 0:
            self.film_frames_remaining -= 1
            return True
        return False

# ── Repetitive vs. Creative Thought ──────────────────────────────────────────
# Bush draws a sharp line (§4): adding a column of figures is "repetitive
# thought" and belongs to machines. Creative thought has no mechanical
# substitute. The memex amplifies human creativity by removing the
# repetitive overhead of retrieval.

def is_repetitive(task: str) -> bool:
    """
    Heuristic sketch of Bush's distinction.
    "True, the machine is sometimes controlled by the keyboard ... but even
    this is avoidable." (§4)
    Repetitive tasks: arithmetic, statistical tables, index lookup.
    Creative tasks: novel associations, synthesis, insight.
    """
    repetitive_keywords = {"arithmetic", "lookup", "sort", "tabulate", "index"}
    return any(kw in task.lower() for kw in repetitive_keywords)

# ── Trail Sharing ─────────────────────────────────────────────────────────────

@dataclass
class TrailLibrarian:
    """
    Bush's social layer: experts publish trails for others to follow.
    "Wholly new forms of encyclopedias will appear, ready-made with a mesh
    of associative trails running through them, ready to be dropped into
    the memex and there amplified." (§8)
    """
    published_trails: dict[str, Trail] = field(default_factory=dict)

    def publish(self, trail: Trail) -> None:
        self.published_trails[trail.name] = trail

    def acquire(self, name: str, memex: Memex) -> None:
        """Drop a published trail into a user's memex."""
        trail = self.published_trails[name]
        memex.trails[name] = trail

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_trail_creation() -> None:
    # Illustrates associative trail: two records linked by user intent, not
    # by any pre-existing classification hierarchy.
    m = Memex()
    r1 = MemexRecord(content="Mendel's pea experiments", title="Mendel 1866")
    r2 = MemexRecord(content="Morgan's Drosophila work",  title="Morgan 1915")
    m.add_record("mendel", r1)
    m.add_record("morgan", r2)
    t = m.create_trail("genetics-lineage")
    m.extend_trail("genetics-lineage", "mendel", note="rediscovered 1900")
    m.extend_trail("genetics-lineage", "morgan", note="chromosomal theory")
    assert len(t.items) == 2
    assert t.notes[0] == "rediscovered 1900"

def test_example_hierarchical_vs_associative() -> None:
    # Illustrates the contrast: a hierarchical index forces a single path;
    # the memex trail allows the same item on many paths simultaneously.
    biology_node: HierarchicalIndex = HierarchicalIndex()
    hi: HierarchicalIndex = HierarchicalIndex(tree={"science": biology_node})
    # In the hierarchical model, to retrieve Mendel you must know "science/biology"
    # In the memex, you arrive via any trail that mentions him.
    assert "science" in hi.tree

def test_example_compression() -> None:
    store = MicrofilmStore(compression_factor=10_000)
    assert store.storage_size_relative() < 0.0002

def test_example_trail_sharing() -> None:
    # Illustrates Bush's vision of expert-curated trails shared across users.
    expert_memex = Memex()
    r = MemexRecord(content="Synthesis on optics", title="Newton 1704")
    expert_memex.add_record("newton-optics", r)
    t = expert_memex.create_trail("optics-history")
    expert_memex.extend_trail("optics-history", "newton-optics")

    librarian = TrailLibrarian()
    librarian.publish(t)

    user_memex = Memex()
    librarian.acquire("optics-history", user_memex)
    assert "optics-history" in user_memex.trails

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: dry photography / Vocoder details — engineering speculations, not the core information-architecture idea
# uncovered: mathematical compression bounds — back-of-envelope calculations, not an algorithm
# uncovered: "thinking machine" distinction (calculating vs. reasoning) — philosophical aside, code adds no insight
