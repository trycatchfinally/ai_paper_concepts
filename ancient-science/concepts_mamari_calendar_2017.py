"""
Rjabchikov (2017) — "The Ancient Astronomy of Easter Island: The Mamari Tablet Tells (Part 2)"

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

# ── Mamari calendar text (Ca 4-9) ────────────────────────────────────────────

@dataclass
class CalendarEntry:
    """
    One decoded segment of the Mamari tablet's calendar inscription (Ca 4-9).
    Each segment combines glyph IDs, a transliteration, and an astronomical or
    seasonal gloss.  Paper §"The Mamari Calendar Text".
    """
    segment_num: int
    glyph_ids:   list[int]   # Barthel glyph numbers
    rapanui:     str         # reconstructed Old Rapanui text
    gloss:       str         # English astronomical / calendar interpretation

# Abbreviated selection of the 46-segment calendar record; full list in paper.
MAMARI_CALENDAR: list[CalendarEntry] = [
    CalendarEntry(1,  [137, 137, 24, 26],
                  "Raa raa (tea) ari, maa.",
                  "The sun shone brighter and brighter (summer solstice approach)"),
    CalendarEntry(2,  [6, 9, 5, 69, 9],
                  "Ha Niva atua Moko, niva.",
                  "Watching during dark moon (new moon; first night Hiro)"),
    CalendarEntry(5,  [69],
                  "Moko.",
                  "The moon Lizard (= first night Hiro, i.e. new moon night)"),
    CalendarEntry(6,  [44],
                  "Taha.",
                  "The sun set"),
    CalendarEntry(10, [3, 17, 4, 40],
                  "Marama te Tirea (Turea).",
                  "The crescent Tireo (= Tueo); first lunar crescent visible"),
    CalendarEntry(11, [44, 7, 25],
                  "Taha Tuu Hua.",
                  "The star Aldebaran (alpha Tauri) turned in the sky"),
    CalendarEntry(13, [108, 8],
                  "Hiri Matua.",
                  "Stars beta and alpha Centauri lifted themselves"),
    CalendarEntry(15, [21, 3, 7, 7, 26, 26, 26, 4, 15],
                  "Ko hina tuutuu maa-maa-maa atua roa.",
                  "The month Koro (December) came — brightest sun (summer solstice)"),
    CalendarEntry(19, [68, 3, 6, 3],
                  "Hono marama a marama.",
                  "A moon was added to another moon (intercalary count marker)"),
    CalendarEntry(44, [49, 28],
                  "maunga.",
                  "The end (of the lunar count sequence)"),
    CalendarEntry(45, [19, 44, 44, 25, 29, 6, 3],
                  "Ku tua tahua rua a marama.",
                  "During moon Moko (=Hiro) a solar eclipse was possible"),
    CalendarEntry(46, [19, 52, 19, 73, 15, 4, 148, 17, 17, 150],
                  "Ku hiti, ku hea ro atu … hotuhotu.",
                  "But the bright, productive sun elevated itself (eclipse did not fully occur)"),
]

# ── Calendar anchor date ──────────────────────────────────────────────────────

@dataclass
class CalendarAnchor:
    """
    Paper abstract & §"The Mamari Calendar Text": the calendar record begins
    on the summer solstice of December 20, 1680 AD.  The moon was not visible
    earlier that night — consistent with new moon / dark moon (first night Hiro).
    """
    date:          str = "December 20, 1680 AD"
    event:         str = "summer solstice (Southern Hemisphere)"
    lunar_phase:   str = "new moon (moon not visible)"
    peril_noted:   str = "possible solar eclipse; precursor of 1682 comet and tribal war"

CALENDAR_START: CalendarAnchor = CalendarAnchor()

# ── Lunar month structure in the Mamari calendar ──────────────────────────────

@dataclass
class LunarMonthGroup:
    """
    The Mamari calendar groups named lunar months under 'Fish' (Ika = moon goddess Hina)
    and 'Tuna Fish' (Kahi = god Tangaroa) headers.  Paper §"The Mathematical Records".
    """
    header_glyph:  int    # 12 = Ika (fish/moon goddess), 16 = Kahi (tuna/Tangaroa)
    header_rapanui: str
    month_names:   list[str]

IKA_GROUP_1: LunarMonthGroup = LunarMonthGroup(
    header_glyph=12,
    header_rapanui="Ku tuu i Ika",
    month_names=["Ata", "Ari (Ariari)"],                     # segments 20-21
)
IKA_GROUP_2: LunarMonthGroup = LunarMonthGroup(
    header_glyph=12,
    header_rapanui="Ku tuu i Ika",
    month_names=["Maharu", "Hua", "Atua (Haua)", "Hotu"],    # segments 26-27
)
IKA_GROUP_3: LunarMonthGroup = LunarMonthGroup(
    header_glyph=12,
    header_rapanui="Ku tuu i Ika",
    month_names=["Hi (Ina-I-ra)", "Rakau", "Ma-tohi (Omotohi)"],  # segments 29-30
)
KAHI_GROUP_1: LunarMonthGroup = LunarMonthGroup(
    header_glyph=16,
    header_rapanui="Ku tuu i Kahi",
    month_names=["Kokore (×5)"],                              # segments 32-33
)
KAHI_GROUP_2: LunarMonthGroup = LunarMonthGroup(
    header_glyph=16,
    header_rapanui="Ku tuu i Kahi",
    month_names=["Tapu mea", "Matua", "Rongo (Ai/Orongo)"],  # segments 35-36
)
KAHI_GROUP_3: LunarMonthGroup = LunarMonthGroup(
    header_glyph=16,
    header_rapanui="Ku tuu i Kahi",
    month_names=["Tane (Taha/Rongo-Tane)", "Mauri-nui", "Mauri-kero", "Mutu", "Moko (Hiro)"],  # segments 38-39
)

# ── Hono glyph as addition operator ──────────────────────────────────────────

@dataclass
class HonoAddition:
    """
    Glyph 68 hono / ono ('to add, to join') functions as an addition operator
    in both the Mamari calendar counts and rock art at Ahu Raai.
    Paper §"The Mathematical Records: Glyph 68 hono".
    """
    glyph_id:   int = 68
    shape:      str = "turtle"
    operation:  str = "addition / joining"

    def add(self, a: int, b: int) -> int:
        """Rock art example at Ahu Raai: 3 + 2 = 5 (month of Hotu-Matua's arrival)."""
        return a + b

HONO: HonoAddition = HonoAddition()

# ── Dark-moon count (hono haha) ───────────────────────────────────────────────

@dataclass
class DarkMoonCount:
    """
    'Hono haha' in segment 12 (and 42): count of dark moons conducted.
    The lunar panel at Ahu Raai has 29 crescents + 26 dots; three turtle
    glyphs (68) serve as phase markers.  Paper §"The Mathematical Records".
    """
    crescents:  int = 29   # visible lunar days recorded on Ahu Raai panel
    dots:       int = 26   # additional phase counts (cupule marks)
    markers:    int = 3    # turtle (hono) glyphs as separators

    def total_tracked(self) -> int:
        return self.crescents + self.dots  # 55 counts across the lunar cycle

# ── Solar eclipse record ──────────────────────────────────────────────────────

@dataclass
class SolarEclipseRecord:
    """
    Segments 44-46 describe a possible solar eclipse at new moon in month Moko (Hiro).
    A parallel record on the Aruku-Kurenga tablet (Bv 2) encodes a similar event.
    Paper §"About an Astronomical Record on Another Board".
    """
    tablet:       str
    line_ref:     str
    rapanui:      str
    gloss:        str
    outcome:      str   # "possible / precautionary" vs "sun rose normally"

SOLAR_ECLIPSES: list[SolarEclipseRecord] = [
    SolarEclipseRecord(
        tablet="Mamari (C)",
        line_ref="Ca segments 44-46",
        rapanui="Ku tua tahua rua a marama. Ku hiti, ku hea… hotuhotu.",
        gloss="Solar eclipse possible in month Hiro; but the sun elevated itself (no total obscuration)",
        outcome="partial or averted",
    ),
    SolarEclipseRecord(
        tablet="Aruku-Kurenga (B)",
        line_ref="Bv 2",
        rapanui="Kai ika maunga. Make too raa a marama. Ku hea a Ure Rohu.",
        gloss="Solar eclipse at new moon end of lunar month; Makemake took the sun because of the moon; creator rose",
        outcome="partial or averted",
    ),
]

# ── Ahu Marate eclipse-prediction cupule sequence ─────────────────────────────

@dataclass
class CupuleSequence:
    """
    Rock art at Ahu Marate: groups of dots (cupules) — 23, 17, 7, 18, 13 —
    flanked by bird/wing symbols; author interprets as eclipse-prediction device.
    Paper §"About an Astronomical Record…".
    The first three numbers (23/16/7) match a Palaeolithic Siberian calendar device.
    """
    location:  str = "Ahu Marate (Mara tea = The White/Clear Moon)"
    counts:    list[int] = field(default_factory=lambda: [23, 17, 7, 18, 13])
    total:     int = 78         # 23+17+7+18+13

# ── Antares observation ───────────────────────────────────────────────────────

@dataclass
class StarObservation:
    """
    Paper abstract: new data about watchings of star Antares obtained from the text.
    Antares (alpha Scorpii) is noted as a seasonal marker in segment 16 context
    (jyeshtha ~ Antares = Rohini in Indian system).
    """
    star:    str = "Antares (alpha Scorpii)"
    rapanui: str = "Jyestha / Rohini context"
    role:    str = "seasonal marker; noted in calendar alongside Aldebaran and Centaurus"

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_calendar_anchor_december() -> None:
    # Calendar starts at December solstice 1680
    assert "December" in CALENDAR_START.date
    assert "1680" in CALENDAR_START.date
    assert "solstice" in CALENDAR_START.event

def test_example_hono_addition() -> None:
    # Rock art: 3 lines + 2 lines = 5th month (Hotu-Matua's arrival month)
    assert HONO.add(3, 2) == 5

def test_example_dark_moon_count() -> None:
    dmc = DarkMoonCount()
    assert dmc.total_tracked() == 55
    assert dmc.crescents == 29

def test_example_solar_eclipse_both_tablets() -> None:
    tablets = [r.tablet for r in SOLAR_ECLIPSES]
    assert any("Mamari" in t for t in tablets)
    assert any("Aruku-Kurenga" in t for t in tablets)

def test_example_calendar_has_kokore_months() -> None:
    # Kokore months (unnamed dark days) appear as 5-month and 6-month blocks
    kokore = [m for group in [KAHI_GROUP_1] for m in group.month_names]
    assert any("Kokore" in m for m in kokore)

def test_example_cupule_sum() -> None:
    seq = CupuleSequence()
    assert sum(seq.counts) == seq.total

def test_example_aldebaran_in_calendar() -> None:
    # Segment 11: Aldebaran (alpha Tauri) mentioned as seasonal star
    aldebaran_entry = next(
        e for e in MAMARI_CALENDAR if e.segment_num == 11
    )
    assert "Aldebaran" in aldebaran_entry.gloss

def test_example_segment_45_eclipse() -> None:
    eclipse_entry = next(e for e in MAMARI_CALENDAR if e.segment_num == 45)
    assert "eclipse" in eclipse_entry.gloss.lower()

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full 46-segment Mamari calendar transcription — only representative
#            entries modeled; complete glyph-by-glyph table adds no structural insight
# uncovered: Hoa-Hakananaia statue iconography — visual/sculptural description;
#            not code-modelable
# uncovered: initiation rite (take) chant reconstructions — linguistic analysis
#            of ceremonial songs; no algorithmic content
# uncovered: king Hotu-Matua voyage chronology — narrative / genealogical;
#            modeled implicitly via month numbering
# uncovered: Ahu Raai rock art turtle design detail — descriptive archaeology;
#            addition operator captured in HonoAddition dataclass sufficiently
