"""
Rjabchikov (2016) — "The Ancient Astronomy of Easter Island: The Mamari Tablet Tells (Part 1)"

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

# ── Rongorongo glyph system ───────────────────────────────────────────────────

@dataclass
class Glyph:
    """
    Each glyph in the rongorongo script carries a syllabic and/or logographic value.
    Paper uses numeric IDs (e.g. glyph 143, glyph 35) alongside transliterations.
    """
    glyph_id:   int
    reading:    str    # primary phonological reading
    meaning:    str    # lexical/semantic gloss

# Key astronomical glyphs referenced in Part 1
ASTRONOMICAL_GLYPHS: list[Glyph] = [
    Glyph(143, "Pau / Pa-u",  "sign of Halley's Comet (combined with glyph 35)"),
    Glyph(35,  "Pau",         "star Pau; comet marker"),
    Glyph(3,   "marama",      "moon; lunar month (crescent shape)"),
    Glyph(44,  "Taha",        "frigate bird; sun setting; star Aldebaran context"),
    Glyph(17,  "tea/atua roa","bright / great god; eastern tribes"),
    Glyph(68,  "hono / ono",  "to add, to join; turtle shape; addition operator in calendar counts"),
    Glyph(9,   "niva",        "watching; observation (dark moon context)"),
    Glyph(15,  "roa",         "to grow; to rise"),
    Glyph(6,   "ha / a",      "causative prefix; particle introducing names"),
    Glyph(50,  "i / hi",      "particle; rising"),
]

# ── Halley's Comet record (1682 AD) ──────────────────────────────────────────

@dataclass
class CometRecord:
    """
    Decoded passage from Mamari tablet (Cb 9) describing Halley's Comet 1P/Halley.
    Paper §"The Report about Halley's Comet of 1682 A.D."
    """
    tablet:           str   # rongorongo tablet identifier
    line_ref:         str   # tablet line/section (e.g. "Cb 9")
    comet:            str
    year_ad:          int
    constellation:    str   # comet's observed constellation
    observation_dates: list[int]  # day of September cited
    peak_tail_degrees: float      # observed tail length in degrees

HALLEY_1682: CometRecord = CometRecord(
    tablet="Mamari (C)",
    line_ref="Cb 9",
    comet="1P/Halley",
    year_ad=1682,
    constellation="Virgo",
    observation_dates=[7, 10, 17, 18],   # September 1682; paper cites Kronk (1999:373)
    peak_tail_degrees=160.0,              # ~160° tail on Sept 17; Belyaev & Churyumov 1985
)

@dataclass
class CometRecord1835:
    """
    Decoded passage from Great Washington tablet (Sa 4) about Halley's Comet 1835.
    Paper §"The Report about Halley's Comet of 1835 A.D."
    """
    tablet:        str = "Great Washington (S)"
    line_ref:      str = "Sa 4"
    comet:         str = "1P/Halley"
    year_ad:       int = 1835
    date_oct:      int = 19       # October 19, 1835; paper cites Belyaev & Churyumov
    brightness:    str = "slightly brighter than Aldebaran (alpha Tauri)"
    lunar_month:   str = "Tangaroa-uri (ending); Ruti (new moon Oct 22)"

HALLEY_1835: CometRecord1835 = CometRecord1835()

# ── Rapanui lunar calendar months ────────────────────────────────────────────

@dataclass
class LunarMonth:
    """
    Rapanui lunar-month names used in the Mamari calendar text.
    The calendar year began in Maru (June); months are named for celestial events
    and seasonal activities.  Paper §"The Report…" and cross-references.
    """
    number:   int      # ordinal position in the Rapanui year
    name:     str      # Rapanui name
    approx_gregorian: str   # rough modern calendar equivalent

RAPANUI_MONTHS: list[LunarMonth] = [
    LunarMonth(1,  "Maru (Maro)",        "June"),
    LunarMonth(2,  "Hora-iti",           "August"),
    LunarMonth(3,  "Hora-nui / Horahora","September"),
    LunarMonth(4,  "Tangaroa-uri",       "October"),
    LunarMonth(5,  "Ruti",               "November"),
    LunarMonth(18, "Motohi (Omotohi)",   "~Sept 17-18 in 1682 context"),
]

# ── Cross-tablet astronomical records ────────────────────────────────────────

class Tablet(str, Enum):
    MAMARI           = "C"   # Mamari
    GREAT_SANTIAGO   = "H"
    GREAT_ST_PETE    = "P"
    SMALL_ST_PETE    = "Q"
    ARUKU_KURENGA    = "B"
    SMALL_SANTIAGO   = "G"
    SANTIAGO_STAFF   = "I"
    TAHUA            = "A"

@dataclass
class CrossReading:
    """
    Parallel passages across tablets that share identical or near-identical glyph sequences,
    indicating a common proto-text (royal rongorongo school template).
    Paper §"The Cross-readings in Different Rongorongo Inscriptions".
    """
    tablets:     list[Tablet]
    line_refs:   list[str]
    shared_glyphs: list[int]   # glyph IDs appearing in all versions
    content:     str

SUNRISE_MOON_PARALLEL: CrossReading = CrossReading(
    tablets=[Tablet.GREAT_SANTIAGO, Tablet.GREAT_ST_PETE],
    line_refs=["Hv 8", "Pv 9-10"],
    shared_glyphs=[15, 61, 9, 6, 27, 62, 24],   # roa, Hina, niva, ha, etc.
    content="Astronomer Rau (Rahu) at Tongariki watching sunrise and rising moon",
)

# ── Bird-man cult and astronomical calendar ───────────────────────────────────

@dataclass
class BirdManEvent:
    """
    Annual festival: a hopu (servant) fetches the first sooty-tern egg from islet
    Motu Nui; the winning warrior becomes bird-man (tangata manu).
    Paper: event timed to month Hora-nui (September).
    Astronomical significance: comet of 1682 arrived during this battle season.
    """
    islet:        str = "Motu Nui"
    month:        str = "Hora-nui (September)"
    sacred_bird:  str = "sooty tern (manu-tara)"
    deity:        str = "Makemake (sun god)"
    egg_role:     str = "incarnation of Makemake; confers bird-man title"

# ── God Makemake glyph symbolism ──────────────────────────────────────────────

@dataclass
class Deity:
    """Rapanui deity as it appears in rongorongo astronomical/cultic records."""
    name:        str
    role:        str
    glyph_ids:   list[int]   # principal glyphs used to write the deity's name

MAKEMAKE: Deity = Deity(
    name="Makemake (Tiki-Makemake, Maki, Make)",
    role="creator god; sun god; granted wealth; associated with sooty terns and comet imagery",
    glyph_ids=[26, 19, 31],   # Ma-ki, Make in various forms
)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_halley_1682_in_virgo() -> None:
    # Paper confirms comet was in Virgo on the decoded dates
    assert HALLEY_1682.constellation == "Virgo"
    assert 7 in HALLEY_1682.observation_dates
    assert 17 in HALLEY_1682.observation_dates

def test_example_halley_1835_october() -> None:
    assert HALLEY_1835.year_ad == 1835
    assert HALLEY_1835.date_oct == 19

def test_example_comet_glyph_present() -> None:
    # Glyph 143 is the Halley's Comet sign
    ids = [g.glyph_id for g in ASTRONOMICAL_GLYPHS]
    assert 143 in ids and 35 in ids

def test_example_turtle_glyph_is_addition() -> None:
    # Glyph 68 (hono/ono) acts as addition operator in calendar counts
    turtle = next(g for g in ASTRONOMICAL_GLYPHS if g.glyph_id == 68)
    assert "add" in turtle.meaning.lower()

def test_example_months_include_hora_nui() -> None:
    names = [m.name for m in RAPANUI_MONTHS]
    assert any("Hora-nui" in n for n in names)

def test_example_cross_reading_both_tablets() -> None:
    # Parallel sunrise-moon record appears on Great Santiago and Great St. Petersburg
    assert Tablet.GREAT_SANTIAGO in SUNRISE_MOON_PARALLEL.tablets
    assert Tablet.GREAT_ST_PETE in SUNRISE_MOON_PARALLEL.tablets

def test_example_bird_man_month() -> None:
    assert "September" in BirdManEvent().month

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full rongorongo glyph corpus (~120 signs) — large specialist table;
#            only astronomically relevant glyphs modeled here
# uncovered: detailed astronomical simulation cross-checks (RedShift software) —
#            positional astronomy outputs; no code insight beyond what dates imply
# uncovered: Rapanui king genealogies (Hiti, Toki, Po-a lineage) — historical
#            list; tangential to astronomical content
# uncovered: linguistic reconstructions (PPN *teki, Mangarevan cognates) —
#            comparative Polynesian linguistics; not code-modelable
# uncovered: rock art at Hanga Ohio and Ahu panels — iconographic argument;
#            described textually
