"""
Gonçalves (2013) — "Mesopotamian lexical lists: structure, history, and interpretations"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── List types ────────────────────────────────────────────────────────────────

class ListType(Enum):
    SIGN_LIST   = "sign_list"    # lists of cuneiform signs (graphemic level)
    THEMATIC    = "thematic"     # objects grouped by semantic domain (e.g. trees, wooden objects)
    BILINGUAL   = "bilingual"    # Sumerian entry + Akkadian translation side-by-side
    SYLLABARY   = "syllabary"    # sign values for pronunciation — aids oral reproduction of Sumerian


class ListFunction(Enum):
    PEDAGOGICAL  = "pedagogical"  # Old Babylonian period: memory aids for scribal students (eduba)
    CANONICAL    = "canonical"    # post-OB period: reference material in palace libraries (Assurbanipal)
    # paper notes 20–30% of tablets in Assurbanipal's library were lexical lists


@dataclass
class LexicalEntry:
    """One row on a clay tablet — the atomic unit of a lexical list."""
    sign_form:   str                    # cuneiform sign or sign combination as written on the tablet
    sumerian:    str                    # Sumerian reading (may be empty for sign lists)
    translation: Optional[str] = None  # Akkadian gloss; present in bilingual lists, absent in monolingual


@dataclass
class TextualInstance:
    """A concrete list inscribed on a specific clay tablet (the 'tablet text').

    The paper draws a sharp distinction between the idealized 'canonical text' that
    scribes memorized and any given physical instantiation of it. Multiple tablets
    can instantiate the same canonical text with local variation.
    """
    tablet_id:  str                       # archaeological or museum identifier
    site:       str                       # provenance (e.g. Nippur, Ur)
    period:     str                       # e.g. "Old Babylonian", "Neo-Assyrian"
    entries:    list[LexicalEntry] = field(default_factory=list)
    list_type:  ListType = ListType.THEMATIC


@dataclass
class CanonicalList:
    """The idealized, reconstructed text underlying a family of tablet instances.

    The paper describes this as the 'abstract text' from which concrete tablet
    realizations derive — analogous to a Platonic form vs. particular tokens.
    Reconstruction is the goal of MSL (Materialien zum sumerischen Lexikon, begun 1937).
    """
    name:       str                     # conventional name, e.g. "Ur5-ra = hubullu", "Proto-Ea"
    list_type:  ListType = ListType.THEMATIC
    entries:    list[LexicalEntry] = field(default_factory=list)
    instances:  list[TextualInstance] = field(default_factory=list)

    def variation_count(self) -> int:
        """Number of distinct tablet witnesses — a proxy for canonical spread."""
        return len(self.instances)


# ── Historical phases ──────────────────────────────────────────────────────────

@dataclass
class HistoricalPhase:
    """One period in the multi-millennium evolution of lexical lists.

    The paper traces lists from Uruk IV (c. 3200 BCE) through the Seleucid period
    (post-332 BCE), showing a shift from flexible pedagogical tools to fixed canon.
    """
    name:           str
    approx_dates:   str            # rough BCE range for orientation
    function:       ListFunction
    language_shift: str            # dominant spoken language during this phase
    notes:          str


PHASES: list[HistoricalPhase] = [
    HistoricalPhase(
        name="Uruk IV–III",
        approx_dates="c. 3200–3000 BCE",
        function=ListFunction.PEDAGOGICAL,
        language_shift="Sumerian (native spoken language)",
        notes="Earliest lexical lists; emerged alongside cuneiform script itself",
    ),
    HistoricalPhase(
        name="Old Babylonian",
        approx_dates="c. 2000–1600 BCE",
        function=ListFunction.PEDAGOGICAL,
        language_shift="Akkadian replacing Sumerian as spoken tongue",
        notes="Lists serve the eduba (scribal school); high inter-site variation; "
              "Sumerian is now a learned prestige language, not a mother tongue",
    ),
    HistoricalPhase(
        name="Neo-Assyrian / Canonical",
        approx_dates="c. 900–600 BCE",
        function=ListFunction.CANONICAL,
        language_shift="Akkadian dominant; Sumerian purely written",
        notes="Lists grow much larger than memorization warrants; placed in palace libraries; "
              "'canonization' process freezes content",
    ),
    HistoricalPhase(
        name="Seleucid",
        approx_dates="c. 312–63 BCE",
        function=ListFunction.CANONICAL,
        language_shift="Greek overlaying Aramaic and Akkadian",
        notes="Some lists include Greek transcriptions of Sumerian pronunciations — "
              "evidence that the tradition persisted into the Hellenistic period",
    ),
]


# ── Scribal curriculum ────────────────────────────────────────────────────────

@dataclass
class ScribalCurriculum:
    """The ordered sequence of lexical lists a student scribe would copy.

    The paper argues that lexical and mathematical texts are inseparable in Old
    Babylonian scribal education — both genres emerged from the same institutional
    context (the eduba) and both served knowledge-production as well as transmission.
    """
    period:         str
    ordered_lists:  list[str]   # canonical list names in approximate pedagogical order
    math_texts:     list[str]   # companion mathematical texts studied in the same context

    def is_integrated(self) -> bool:
        """True when lexical and math corpora co-occur in the same institutional setting."""
        return len(self.math_texts) > 0


# ── Tablet vs. ideal text ─────────────────────────────────────────────────────

def reconstruct_canonical(instances: list[TextualInstance]) -> list[LexicalEntry]:
    """Stub: recover the idealized entry sequence from multiple tablet witnesses.

    Real reconstruction (as done by MSL) requires careful philological comparison;
    this stub captures the conceptual shape of the problem.
    """
    # collect all entry sign forms across instances, preserving majority order
    freq: dict[str, int] = {}
    for inst in instances:
        for entry in inst.entries:
            freq[entry.sign_form] = freq.get(entry.sign_form, 0) + 1
    # majority-vote ordering is a gross simplification of MSL methodology
    ordered = sorted(freq, key=lambda k: -freq[k])
    return [LexicalEntry(sign_form=s, sumerian="") for s in ordered]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_lexical_entry_types() -> None:
    # illustrates the three entry shapes: monolingual, bilingual, sign-only
    sign_only  = LexicalEntry(sign_form="AN", sumerian="")
    monolingual = LexicalEntry(sign_form="AN", sumerian="an", translation=None)
    bilingual   = LexicalEntry(sign_form="AN", sumerian="an", translation="šamû")  # sky/heaven
    assert sign_only.translation is None
    assert bilingual.translation == "šamû"


def test_example_canonical_vs_instance() -> None:
    # illustrates the paper's core distinction between abstract text and tablet realization
    entry = LexicalEntry(sign_form="GIŠ", sumerian="giš", translation=None)
    tablet_a = TextualInstance(
        tablet_id="CBS-123", site="Nippur", period="Old Babylonian", entries=[entry]
    )
    tablet_b = TextualInstance(
        tablet_id="CBS-456", site="Ur", period="Old Babylonian", entries=[entry]
    )
    canonical = CanonicalList(
        name="Proto-Ea", list_type=ListType.SIGN_LIST, instances=[tablet_a, tablet_b]
    )
    assert canonical.variation_count() == 2


def test_example_historical_phases() -> None:
    # verifies the four-phase model is populated and covers Uruk through Seleucid
    assert len(PHASES) == 4
    assert PHASES[0].name == "Uruk IV–III"
    assert PHASES[-1].name == "Seleucid"


def test_example_curriculum_integration() -> None:
    # illustrates the paper's claim that lexical and math texts are institutionally inseparable
    curriculum = ScribalCurriculum(
        period="Old Babylonian",
        ordered_lists=["Proto-Ea", "Proto-Aa", "Ur5-ra = hubullu"],
        math_texts=["multiplication tables", "area calculations"],
    )
    assert curriculum.is_integrated()


def test_example_reconstruction() -> None:
    # illustrates the MSL reconstruction task in miniature
    e1 = LexicalEntry(sign_form="AN", sumerian="an")
    e2 = LexicalEntry(sign_form="KI", sumerian="ki")
    inst1 = TextualInstance("t1", "Nippur", "OB", entries=[e1, e2])
    inst2 = TextualInstance("t2", "Ur", "OB", entries=[e1])
    result = reconstruct_canonical([inst1, inst2])
    assert result[0].sign_form == "AN"  # appears in both → ranks first


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific named lists (Ur5-ra, Proto-Aa, Nabnitu, etc.) — enumeration
#            without structural difference; listing names adds no modeling insight
# uncovered: MSL editorial methodology — detailed philological reconstruction
#            process is documentation, not modelable algorithm
# uncovered: Proust's argument on inseparability — qualitative historiographic
#            claim; mathematical proof would not add insight
# uncovered: Greek transcription examples from Seleucid tablets — orthographic
#            curiosity; no structural concept to model
