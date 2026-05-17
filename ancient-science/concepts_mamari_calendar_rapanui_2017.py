"""
Rjabchikov (2017) — "The Ancient Astronomy of Easter Island: The Mamari Tablet Tells (Part 3)"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Rongorongo glyph system ────────────────────────────────────────────────────

# Each glyph in the rongorongo script is identified by an integer code
# (Barthel numbering used in paper, e.g. glyph 69 = moko/lizard)
GlyphCode = int

@dataclass
class Glyph:
    code:     GlyphCode
    reading:  str              # phonetic reading, e.g. "moko", "tea", "hina"
    meaning:  str              # glossed meaning, e.g. "lizard/moon", "light/day"
    is_lunar: bool = False     # True if glyph relates to lunar reckoning

# Key glyphs mentioned in the paper (Table in §"New Mathematical Notes")
GLYPH_MOKO    = Glyph(69,  "moko",  "Lizard / moon god Hiro",        is_lunar=True)
GLYPH_TEA     = Glyph(17,  "tea",   "white / light / day / sun",     is_lunar=False)
GLYPH_ONO     = Glyph(68,  "ono",   "to add / to join",              is_lunar=False)  # addition operator
GLYPH_MARAMA  = Glyph(3,   "marama","moon / month",                  is_lunar=True)
GLYPH_TAHI    = Glyph(58,  "tahi",  "first / one",                   is_lunar=False)
GLYPH_TAHA    = Glyph(44,  "taha",  "disappearance / to set (sun)",  is_lunar=False)
GLYPH_HUNGA   = Glyph(25,  "hunga", "to hide",                       is_lunar=True)   # cf. Maori huna

# ── Mamari tablet calendar record ─────────────────────────────────────────────

# The Mamari (C) tablet contains a calendar record in lines Ca 4-12 (paper Fig. 1-2)
# The core formula "hunga moko marama tahi, taha" = "the first moon Lizard is hidden"
# marks the new moon (conjunction); it is repeated to count successive new moons.

@dataclass
class MamariSegment:
    label:      str             # e.g. "a", "b", ..., "g" — segments of Ca 10-12
    glyphs:     list[GlyphCode] # raw glyph codes from the inscription
    rapanui:    str             # reconstructed Rapanui text
    translation: str            # English gloss

# Segments (c)-(f) of figure 2: counting new moons toward month Hora-nui (September)
# paper §"New Mathematical and Astronomical Notes on the Mamari Tablet"
SEGMENTS: list[MamariSegment] = [
    MamariSegment("c",  [25,28,69,3,58,44,73,17,68,17,17,68],
                  "Hunga Moko marama tahi, taha; he tea, ono, tea, tea, ono.",
                  "1st moon hidden; 1st light + 2nd light +"),
    MamariSegment("d",  [25,28,69,3,58,44,73,17,17,17,68,17],
                  "Hunga Moko marama tahi, taha; he tea, tea, tea, ono, tea.",
                  "1st moon hidden; 3rd light + 4th light"),
    MamariSegment("e",  [25,28,69,3,58,44,73,17,5,69,17,17,5,69,17,17,17,5,69,17],
                  "Hunga Moko marama tahi, taha; [1st,2nd,3rd new moons of Lizard], (next) day",
                  "1st,2nd,3rd new moons counted; one more day"),
    MamariSegment("f",  [25,28,69,3,58,44,73,6,17],
                  "Hunga Moko marama tahi, taha; (h)e ha tea.",
                  "1st moon hidden; 4th light = 4th new moon = month Hora-nui"),
]

# ── Lunar calendar arithmetic ──────────────────────────────────────────────────

# The priest-astronomers (tangata rongorongo) counted months from the winter solstice
# (June), so:
#   month 1 = Maru         (June,  winter solstice)
#   month 4 = Hora-nui     (September, vernal equinox) — bird-man election month
# Paper §"Month of the Vernal Equinox as the General Calendar Event of the Bird-Man Cult"

MONTH_NAMES: list[str] = [
    "Maru",      # 1 – winter solstice (June); first month of the year
    "",          # 2 – unnamed in paper
    "",          # 3 – unnamed in paper
    "Hora-nui",  # 4 – vernal equinox (September); sooty-tern arrival / bird-man election
]

def month_for_new_moon_count(n: int) -> Optional[str]:
    """Return named month for the n-th new moon (1-based), if known."""
    if 1 <= n <= len(MONTH_NAMES) and MONTH_NAMES[n - 1]:
        return MONTH_NAMES[n - 1]
    return None

# ── Glyph 68 as addition operator ─────────────────────────────────────────────

# The paper identifies glyph 68 (ono = "to add; to join") as a mathematical operator
# in the calendar record (Ca 4-9), like a "+" sign between day counts.
# Paper §"New Mathematical and Astronomical Notes"

def apply_addition_operator(counts: list[int]) -> int:
    """Sum day/moon counts separated by the 'ono' addition operator (glyph 68)."""
    return sum(counts)

# ── Bird-man cult and the number four ─────────────────────────────────────────

# The number four (ha) appears throughout Rapanui belief: four winds, four seasons,
# four islets. The calendar's fourth month Hora-nui encodes this symbolically.
# Paper §"The Number Four in the Rapanui Beliefs"

SACRED_NUMBER_FOUR: int = 4  # ha — four new moons counted to reach Hora-nui

@dataclass
class BirdManEvent:
    month:        str   = "Hora-nui"  # fourth month; vernal equinox (September)
    new_moon_seq: int   = 4           # fourth new moon from the year's start
    location:     str   = "Orongo"    # sacred village; site of sun-stone calendar
    sign:         str   = "sooty tern egg found on Motu Nui islet"

# ── Mamari tablet as school primer ────────────────────────────────────────────

# The paper argues the Mamari board was the main lesson-book in the royal rongorongo
# school (Hare Titaha) under king Nga Ara; segments (c)-(f) were the central text
# recited at annual readings (§"Mamari Board in the Rongorongo School").

@dataclass
class RongorongoSchool:
    name:          str = "Hare Titaha"   # "The House at the former border"
    king:          str = "Nga Ara"
    primer_tablet: str = "Mamari (C)"
    annual_event:  str = "Anakena readings — taki manu tau (appearance of birds / season)"

# ── Sun-stone calendar at Orongo ──────────────────────────────────────────────

# Stone calendar device at Orongo determined equinox / solstice dates.
# Stone at Mataveri had two incised lines: day before vernal equinox of 1775 AD
# and the day of the summer solstice (Liller 1989; Rjabchikov 2016a).
# Paper §"Month of the Vernal Equinox"

@dataclass
class SunStoneCalendar:
    location:   str = "Orongo / Mataveri"
    functions:  list[str] = field(default_factory=lambda: [
        "mark vernal equinox",
        "mark summer solstice",
        "mark winter solstice (start of year)",
    ])

# ── Ahu Atanga astronomical basis ─────────────────────────────────────────────

# The paper claims the astronomical basis of Ahu Atanga (a ceremonial platform)
# has been decoded. Exact details are referenced to prior work (Rjabchikov).
# Modelled here as a stub.

@dataclass
class AhuAtanga:
    name: str = "Ahu Atanga (A Tanga)"
    orientation: str = "solar / equinox"      # decoded in this paper (claimed)
    notes: str = "astronomical basis decoded; details in prior Rjabchikov work"

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_new_moon_counting() -> None:
    # illustrates the counting of new moons (months) via the Mamari segments
    counts = [1, 1, 1, 1]          # four new moons counted via glyphs tea + ono
    total = apply_addition_operator(counts)
    assert total == SACRED_NUMBER_FOUR
    assert month_for_new_moon_count(total) == "Hora-nui"

def test_example_glyph_reading() -> None:
    # illustrates how glyph 69 (moko) carries both lizard and lunar meanings
    assert GLYPH_MOKO.is_lunar
    assert GLYPH_ONO.reading == "ono"   # addition operator in calendar record

def test_example_bird_man_event() -> None:
    # illustrates the ritual structure triggered by the fourth-month new moon
    evt = BirdManEvent()
    assert evt.new_moon_seq == 4
    assert evt.month == "Hora-nui"

def test_example_school_primer() -> None:
    # illustrates the Mamari tablet's role as the royal school lesson-book
    school = RongorongoSchool()
    assert "Mamari" in school.primer_tablet

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: cross-readings of individual glyph variants (§"Cross-Readings") — too many
#            variant-specific symbol mappings; adds no structural insight in code
# uncovered: parallel records on other tablets (Great Santiago, Aruku-Kurenga) — this
#            is textual comparison work, not computable structure
# uncovered: Andean/Peruvian origin hypotheses — speculative etymology; no computable model
# uncovered: Tanema / Pitcairn place-name etymology — single isolated argument; no structure
# uncovered: mathematical proofs for equivalences — code doesn't add insight over paper text
