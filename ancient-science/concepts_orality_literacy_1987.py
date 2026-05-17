"""
Ong (1987) — "Orality-Literacy Studies and the Unity of the Human Race"
Oral Tradition 2/1, pp. 371-82.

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

# ── Media Epochs ──────────────────────────────────────────────────────────────

class MediaEpoch(Enum):
    """Sequential eras in Ong's technologizing-of-the-word framework (§III)."""
    PRIMARY_ORALITY  = auto()   # paper: "primary orality" — no knowledge of writing
    CHIROGRAPHY      = auto()   # paper: "chirography" — handwriting / manuscript culture
    TYPOGRAPHY       = auto()   # paper: "typography" / print culture (Gutenberg onward)
    SECONDARY_ORALITY = auto()  # paper: "secondary orality" — telephone, radio, TV, computer
                                #        depends on writing and print for its own existence (§II)

# Each epoch restructures consciousness; they form "a continuum" despite "radical breaks" (§III).
EPOCH_ORDER: list[MediaEpoch] = [
    MediaEpoch.PRIMARY_ORALITY,
    MediaEpoch.CHIROGRAPHY,
    MediaEpoch.TYPOGRAPHY,
    MediaEpoch.SECONDARY_ORALITY,
]

def epoch_index(epoch: MediaEpoch) -> int:
    """Ordinal position in Ong's progression — not a value judgment."""
    return EPOCH_ORDER.index(epoch)


# ── Culture / Consciousness Model ─────────────────────────────────────────────

@dataclass
class Culture:
    """
    A human culture situated along Ong's orality-literacy axis (§§II-III).

    Ong insists the axis is descriptive, not evaluative: "oral" replaces
    earlier denigrating labels like 'savage', 'primitive', 'prelogical' (§III).
    """
    name:          str
    dominant_epoch: MediaEpoch
    literacy_degree: float          # 0.0 = fully oral; 1.0 = effectively literate
                                    # paper: "effectively literate, high-technology cultures"
                                    # vs. "cultures still largely oral" (§III)
    has_high_tech:   bool = False   # paper: high-technology correlates with literacy (§III)

    @property
    def is_primarily_oral(self) -> bool:
        """paper: 'primary oral' — no acquaintance with even the idea of writing."""
        return self.dominant_epoch == MediaEpoch.PRIMARY_ORALITY and self.literacy_degree < 0.1

    @property
    def is_secondary_oral(self) -> bool:
        """paper: secondary orality demands writing/print/computers for its operation (§II)."""
        return self.dominant_epoch == MediaEpoch.SECONDARY_ORALITY


# ── Thought-Form Contrast ──────────────────────────────────────────────────────

@dataclass
class ThoughtForms:
    """
    Characteristic cognitive tendencies of a culture, shaped by its media epoch.

    Ong: "thought-forms are just as human as ours" — oral ≠ inferior (§III).
    Differences arise from "the oral economy of managing language and thought."
    """
    narrativizes_existence:  bool   # oral cultures: situate knowledge in story / event
                                    # paper: "oral cultures concern themselves with doings,
                                    #         with happenings, not with being as such" (§IV)
    analytic_linear:         bool   # literate cultures: sequential, decontextualized argument
                                    # paper: "tight, sequential, linear, 'logical'" (§IV)
    can_ask_about_being:     bool   # paper: metaphysics requires writing to even pose the
                                    # question; cites Havelock on Presocratics (§IV, item 2)
    rhetorical_orientation:  bool   # oral: persuasion, agonistic style; writing preserves
                                    # oral residue for centuries (§II, double-entry bookkeeping)

ORAL_THOUGHT: ThoughtForms = ThoughtForms(
    narrativizes_existence=True,
    analytic_linear=False,
    can_ask_about_being=False,   # paper: oral peoples find metaphysical questions "trivializing"
    rhetorical_orientation=True,
)

LITERATE_THOUGHT: ThoughtForms = ThoughtForms(
    narrativizes_existence=False,
    analytic_linear=True,
    can_ask_about_being=True,    # writing is a necessary (not sufficient) condition (§IV)
    rhetorical_orientation=False,
)


# ── Technology-of-the-Word Model ───────────────────────────────────────────────

@dataclass
class WordTechnology:
    """
    Writing, print, and computer as successive 'technologizings of the word' (§IV).

    Ong's key claim: these are interior technologies — developed in service of
    human consciousness, not the material world.  "The human mind took them into
    itself for its own use" (§IV conclusion).
    """
    name:          str
    epoch:         MediaEpoch
    enables_science: bool           # paper item (1): science requires writing (§IV)
    enables_metaphysics: bool       # paper item (2): metaphysics additionally needs writing
                                    # to *perceive its own subject-matter* (§IV)
    mass_producible: bool           # paper item (3): printing press — first machine with
                                    # replaceable parts to mass-produce objects made of
                                    # replaceable parts; it produced books, not swords (§IV)
    extraneous_to_mind: bool        # paper: Plato's Phaedrus — writing is "extraneous" even
                                    # though the mind cannot achieve science without it (§IV)

WRITING: WordTechnology = WordTechnology(
    name="writing",
    epoch=MediaEpoch.CHIROGRAPHY,
    enables_science=True,
    enables_metaphysics=True,
    mass_producible=False,
    extraneous_to_mind=True,        # Plato's Phaedrus, Seventh Letter (§IV)
)

PRINT: WordTechnology = WordTechnology(
    name="print",
    epoch=MediaEpoch.TYPOGRAPHY,
    enables_science=True,
    enables_metaphysics=True,
    mass_producible=True,           # paper: printing press as first mass-production machine (§IV)
    extraneous_to_mind=True,
)

COMPUTER: WordTechnology = WordTechnology(
    name="computer",
    epoch=MediaEpoch.SECONDARY_ORALITY,
    enables_science=True,
    enables_metaphysics=True,
    mass_producible=True,
    extraneous_to_mind=True,        # paper: humanizing the computer is the open challenge (§IV)
)

WORD_TECHNOLOGIES: list[WordTechnology] = [WRITING, PRINT, COMPUTER]

# paper: "a direct line" connecting writing → print → computer,
# "moving toward greater and greater linear, quantified analysis" (§IV conclusion)
def direct_line(technologies: list[WordTechnology]) -> bool:
    """Each technology extends and intensifies the interior alliance started by writing."""
    epochs = [epoch_index(t.epoch) for t in technologies]
    return epochs == sorted(epochs)   # strictly increasing order of epochs


# ── Oral Residue ───────────────────────────────────────────────────────────────

@dataclass
class OralResidue:
    """
    Oral patterns surviving inside literate or print artifacts (§II).

    Paper examples:
    - Literary forms: oral residue in epic, Beowulf (§III)
    - Academic Latin: chirographically controlled but *orally targeted*, governed by rhetoric (§II)
    - Double-entry bookkeeping: invented for rhetorical persuasion; accounts read aloud;
      "auditor" < Latin audire (to hear) preserves the oral-aural world (§II)
    """
    host_artifact:  str             # e.g. "double-entry bookkeeping", "academic Latin", "Beowulf"
    oral_feature:   str             # e.g. "rhetorical persuasion", "read aloud", "agonistic style"
    lexical_trace:  Optional[str]   # surviving word that encodes the oral origin
                                    # e.g. "auditor" from audire (§II)
    epoch_of_host:  MediaEpoch

BOOKKEEPING_RESIDUE: OralResidue = OralResidue(
    host_artifact="double-entry bookkeeping",
    oral_feature="rhetorical persuasion — balance of debit/credit as persuasive harmony",
    lexical_trace="auditor",        # still today called an 'auditor', i.e. a hearer (§II)
    epoch_of_host=MediaEpoch.CHIROGRAPHY,
)


# ── Secondary Orality Paradox ──────────────────────────────────────────────────

@dataclass
class SecondaryOralityProfile:
    """
    Secondary orality maximizes both orality *and* literacy simultaneously (§III).

    This is Ong's paradox: electronics "builds up both orality and literacy" but
    the results differ from pre-electronic forms "in organization and social import."
    """
    medium:                    str
    amplifies_oral_utterance:  bool   # telephone, radio, TV fill the air with words
    amplifies_analytic_linear: bool   # computer extends writing's linear analysis to
                                      # "an unimaginable extent" (§II)
    requires_writing_print:    bool   # secondary orality depends on writing for its being (§II)

TELEPHONE = SecondaryOralityProfile(
    medium="telephone",
    amplifies_oral_utterance=True,
    amplifies_analytic_linear=False,
    requires_writing_print=True,
)

COMPUTER_AS_MEDIUM = SecondaryOralityProfile(
    medium="computer",
    amplifies_oral_utterance=False,
    amplifies_analytic_linear=True,   # extends writing's linear analysis to unprecedented degree
    requires_writing_print=True,
)

def is_paradoxical_amplifier(profile: SecondaryOralityProfile) -> bool:
    """True when the medium simultaneously intensifies both poles — the secondary-orality paradox."""
    return profile.amplifies_oral_utterance or profile.amplifies_analytic_linear


# ── Empathy Bridge ─────────────────────────────────────────────────────────────

@dataclass
class EmpathyBridge:
    """
    Ong's argument that orality-literacy knowledge enables cross-cultural empathy (§III).

    Knowing what writing does to *our* consciousness lets literates enter oral
    consciousness "reflectively" — never directly (primary oral peoples cannot
    reflect on orality by contrast with literacy they do not know).
    The bridge works diachronically (across time) and synchronically (across space).
    """
    from_culture:         Culture
    to_culture:           Culture
    mode:                 str           # "reflective" — the only available mode for literates
    diachronic:           bool          # across historical eras
    synchronic:           bool          # across contemporary cultures

    def literacy_gap(self) -> float:
        """Magnitude of the orality-literacy difference to be bridged."""
        return abs(self.from_culture.literacy_degree - self.to_culture.literacy_degree)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_epoch_ordering() -> None:
    # paper's four-epoch sequence forms a strict developmental line
    assert direct_line(WORD_TECHNOLOGIES)
    assert epoch_index(MediaEpoch.PRIMARY_ORALITY) < epoch_index(MediaEpoch.CHIROGRAPHY)
    assert epoch_index(MediaEpoch.CHIROGRAPHY)     < epoch_index(MediaEpoch.TYPOGRAPHY)
    assert epoch_index(MediaEpoch.TYPOGRAPHY)      < epoch_index(MediaEpoch.SECONDARY_ORALITY)

def test_example_oral_vs_literate_thought() -> None:
    # oral cultures narrativize; literate cultures analyze — both fully human
    assert ORAL_THOUGHT.narrativizes_existence is True
    assert ORAL_THOUGHT.can_ask_about_being    is False   # metaphysics requires writing
    assert LITERATE_THOUGHT.analytic_linear    is True
    assert LITERATE_THOUGHT.can_ask_about_being is True

def test_example_metaphysics_needs_writing() -> None:
    # paper item (2): writing is necessary for metaphysics to even suggest itself
    for tech in WORD_TECHNOLOGIES:
        if tech.enables_metaphysics:
            assert tech.epoch != MediaEpoch.PRIMARY_ORALITY

def test_example_printing_press_mass_production() -> None:
    # paper item (3): print is the first mass-production machine; writing is not
    assert PRINT.mass_producible   is True
    assert WRITING.mass_producible is False

def test_example_auditor_oral_residue() -> None:
    # "auditor" encodes the pre-literate practice of hearing accounts read aloud (§II)
    assert BOOKKEEPING_RESIDUE.lexical_trace == "auditor"
    assert BOOKKEEPING_RESIDUE.oral_feature.startswith("rhetorical")

def test_example_secondary_orality_paradox() -> None:
    # secondary orality amplifies both poles, but the computer leans analytic
    assert is_paradoxical_amplifier(TELEPHONE)            is True
    assert is_paradoxical_amplifier(COMPUTER_AS_MEDIUM)  is True
    assert COMPUTER_AS_MEDIUM.amplifies_oral_utterance   is False
    assert COMPUTER_AS_MEDIUM.amplifies_analytic_linear  is True
    assert COMPUTER_AS_MEDIUM.requires_writing_print     is True

def test_example_empathy_bridge() -> None:
    # reflective entry: literates can empathize with oral peoples by knowing what
    # writing has done to their own consciousness (§III)
    modern_us = Culture("modern US", MediaEpoch.SECONDARY_ORALITY, literacy_degree=0.95, has_high_tech=True)
    nyanga     = Culture("Nyanga (Zaire)", MediaEpoch.PRIMARY_ORALITY, literacy_degree=0.10)
    bridge = EmpathyBridge(
        from_culture=modern_us,
        to_culture=nyanga,
        mode="reflective",
        diachronic=False,
        synchronic=True,
    )
    assert bridge.literacy_gap() > 0.5
    assert bridge.mode == "reflective"   # never "direct" — primary oral cannot reflect on orality

def test_example_interior_technology() -> None:
    # all three word technologies are "extraneous" to the mind yet indispensable (§IV)
    for tech in WORD_TECHNOLOGIES:
        assert tech.extraneous_to_mind is True
        assert tech.enables_science    is True

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: pongid-linguistics critique — Ong's observation that ape-language experiments
#   unwittingly use a literacy-based (word-list) model; interesting but peripheral to the
#   paper's main argument and resists clean data-structure representation
# uncovered: biblical oral tradition / theology of the Word — Ong's closing section on
#   biblical scholarship and the spoken Word of God (§V); theological argument; no added
#   insight from modeling in code
# uncovered: Teilhard de Chardin cosmology — referenced as a candidate open cosmology;
#   too speculative and under-specified in this paper to model meaningfully
# uncovered: diachronic empathy with specific peoples (Homeric Greeks, Seneca, Mande, etc.)
#   — illustrative enumeration, not a structural contribution; captured in EmpathyBridge
# uncovered: double-entry bookkeeping history (Aho 1985) — treated as one example of oral
#   residue; the bookkeeping mechanism itself is outside Ong's argument
