"""
Boucenna (2007) — "Origin of the numerals / Zero Concept"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The paper argues against the dominant "Indian origin" hypothesis for Hindu-Arabic numerals.
Its core claims:
1. Three distinct concepts of "zero" have been conflated by historians.
2. The Arabic word "Sifr" (for numeral zero) is not a translation of the Sanskrit "Shunya"
   (intuitive zero); "Sifr" and its derivatives pre-existed zero in Arabic.
3. Ghubari numerals (Maghrebi/Western Arabic script) derive from Arabic letter initials
   weighted by Abjad numerical values, with the zero symbol likely derived from the
   initial shape of ص (Sad), first letter of "Sifr".
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional


# ── Three Types of Zero ───────────────────────────────────────────────────────

class ZeroType(Enum):
    """§2 — The paper's central taxonomic move: three concepts collapsed under '0'."""
    INTUITIVE   = auto()   # "intuitive zero" = nothing / rien / lashay; universal pre-mathematical
    NUMERAL     = auto()   # "numeral zero" = positional placeholder symbol; the actual '0' glyph
    MATHEMATICAL = auto()  # "mathematical zero" = modern algebraic identity element; undefined / ∞ issues


@dataclass(frozen=True)
class ZeroConcept:
    """Each concept of zero carries distinct historical provenance and epistemic status."""
    kind:            ZeroType
    arabic_term:     Optional[str]   # Arabic name if applicable
    sanskrit_term:   Optional[str]   # Sanskrit name if applicable
    earliest_culture: str            # culture where this concept is historically attested
    notes:           str


def test_example_three_zeros() -> None:
    """§2 — Instantiate the three zero types to illustrate how they differ."""
    intuitive = ZeroConcept(
        kind=ZeroType.INTUITIVE,
        arabic_term="lashay",          # 'nothing' in Arabic; also French 'rien'
        sanskrit_term="Shunya",        # Brahmagupta's term; means 'emptiness / nothing'
        earliest_culture="Universal",  # known by Egyptians, Greeks, Romans, all societies
        notes=(
            "Shunya ÷ Shunya = Shunya makes sense here because 'nothing ÷ nothing = nothing' "
            "by intuitive reasoning. Boucenna: Brahmagupta only knew this intuitive zero, "
            "not the numeral zero (§2.1)."
        ),
    )

    numeral = ZeroConcept(
        kind=ZeroType.NUMERAL,
        arabic_term="Sifr",            # Arabic; not derived from Shunya — existed before zero (§2.2)
        sanskrit_term=None,            # earliest reliable Indian inscription with positional 0 is 867 AD
        earliest_culture="Babylonian", # two small hooks as positional placeholder; also Maya
        notes=(
            "The Arabo-Islamic world called this 'Sifr'. The symbol 0 (circle) used in Maghreb "
            "was compared to Arabic 'sukun' diacritic by al-Dani (d.1053). Boucenna argues "
            "the shape derives from initial form of ص (Sad), first letter of Sifr."
        ),
    )

    mathematical = ZeroConcept(
        kind=ZeroType.MATHEMATICAL,
        arabic_term=None,
        sanskrit_term=None,
        earliest_culture="Modern",     # defined by modern mathematicians; not ancient
        notes=(
            "0 as algebraic identity, with x/0 being undefined. This is the concept "
            "Brahmagupta did NOT have — he treated 0/0 as 0 (intuitive reasoning). "
            "Conflating this with Shunya is the historiographic error Boucenna criticizes."
        ),
    )

    assert intuitive.kind  == ZeroType.INTUITIVE
    assert numeral.kind    == ZeroType.NUMERAL
    assert mathematical.kind == ZeroType.MATHEMATICAL

    # The paper's core argument: symbol convergence doesn't mean conceptual identity
    # All three are now written "0", but that's because the Ghubari numerals became universal.
    # Historians of the "Indian origin" school conflate all three under one origin story.


# ── Abjad Numerical System ────────────────────────────────────────────────────

# Abjad (also "Hissab El-joummel" / "Guematria") assigns numerical values to
# Arabic and Hebrew letters in a shared ancient Semitic ordering.
# Boucenna's prior work (2006) shows that Ghubari numerals 1–9 derive their shapes
# from the initial forms of the Arabic letters whose Abjad value equals the numeral.

ABJAD_VALUES: dict[str, int] = {
    # Arabic letter → Abjad numerical value (shared with Hebrew equivalents)
    "ا" : 1,    # Alif   → Hebrew Aleph (א)
    "ب" : 2,    # Ba     → Hebrew Beth  (ב)
    "ج" : 3,    # Jim    → Hebrew Gimel (ג)
    "د" : 4,    # Dal    → Hebrew Dalet (ד)
    "ه" : 5,    # Ha     → Hebrew He    (ה)
    "و" : 6,    # Waw    → Hebrew Vav   (ו)
    "ز" : 7,    # Zain   → Hebrew Zayin (ז)
    "ح" : 8,    # Haa    → Hebrew Chet  (ח)
    "ط" : 9,    # Ta     → Hebrew Tet   (ט)
    "ي" : 10,   # Ya     → Hebrew Yodh  (י)  [value 10, not used for the zero glyph]
}


def test_example_abjad_lookup() -> None:
    """Table 1 — verify Abjad values drive glyph selection for numerals 1–9."""
    # The paper's thesis: each Ghubari numeral shape is the stylized initial of the
    # Arabic letter whose Abjad value equals that numeral.
    for letter, value in ABJAD_VALUES.items():
        assert 1 <= value <= 10, f"Abjad value {value} for {letter} out of expected range"

    # Zero has no Abjad value — it is not in the alphabetic counting system.
    # This is why the zero symbol required a different derivation strategy (§2.2).
    zero_has_no_abjad_value = 0 not in ABJAD_VALUES.values()
    assert zero_has_no_abjad_value


# ── Ghubari vs Mashriki Numeral Traditions ────────────────────────────────────

class NumeralTradition(Enum):
    """Two major Arabic-script numeral families descended from the same Abjad roots."""
    GHUBARI  = auto()   # Western Islamic (Maghreb, Spain, North Africa); ancestor of European forms
    MASHRIKI = auto()   # Eastern Islamic (Machrek); the "Arabic-Indic" digits still used in Arabic today


@dataclass(frozen=True)
class NumeralGlyph:
    """A single numeral as it appears in a given tradition."""
    value:     int
    tradition: NumeralTradition
    unicode_repr: str      # approximate Unicode character
    notes:     str


def test_example_numeral_traditions() -> None:
    """§1, Table 1 — the same positional decimal system expressed in two glyph families."""
    ghubari_zero = NumeralGlyph(
        value=0,
        tradition=NumeralTradition.GHUBARI,
        unicode_repr="0",           # circle; the Western form that became European '0'
        notes=(
            "Circle shape. Boucenna: likely derived from initial form of ص (Sad), "
            "first letter of Arabic 'Sifr'. Also compared to Arabic sukun diacritic "
            "by al-Dani (d.1053)."
        ),
    )
    mashriki_zero = NumeralGlyph(
        value=0,
        tradition=NumeralTradition.MASHRIKI,
        unicode_repr="٠",           # raised dot; the Eastern/Arabic-Indic form
        notes=(
            "Dot shape. Boucenna: corresponds to Hebrew letter י (Yodh), 10th letter, "
            "tenth position. The dot, not the circle, is the Eastern Islamic zero symbol."
        ),
    )

    assert ghubari_zero.value == mashriki_zero.value == 0
    assert ghubari_zero.tradition != mashriki_zero.tradition

    # European numerals descend from Ghubari via Iberian Peninsula transmission,
    # not directly from Eastern Arabic-Indic (Mashriki) forms.


# ── "Sifr" Etymology Argument ─────────────────────────────────────────────────

@dataclass(frozen=True)
class EtymologicalClaim:
    """The paper makes a specific etymological argument about 'Sifr' vs 'Shunya' (§2.2)."""
    word:              str
    language:          str
    meaning:           str
    pre_existed_zero:  bool     # did the word exist before the numeral zero appeared?
    notes:             str


def test_example_sifr_etymology() -> None:
    """§2.2 — 'Sifr' is a native Arabic word, not a loanword from Sanskrit 'Shunya'."""
    sifr = EtymologicalClaim(
        word="Sifr",
        language="Arabic",
        meaning=(
            "An empty state that was not expected; an abnormal absence. "
            "The zero fills the emptiness — it does not represent emptiness."
        ),
        pre_existed_zero=True,   # per Ibnou Mandhour's LISSAN EL ARAB dictionary
        notes=(
            "Compare to 'Falsafa' (philosophy), which IS a Greek loanword ('philosophia'). "
            "Sifr is not structured as a borrowing; it and its derivatives appear in classical "
            "Arabic independently of zero's invention. Boucenna cites Lissan El-Arab (Ibnou Mandhour)."
        ),
    )

    shunya = EtymologicalClaim(
        word="Shunya",
        language="Sanskrit",
        meaning="Emptiness / nothing (intuitive zero)",
        pre_existed_zero=True,   # ancient philosophical term, predates Brahmagupta
        notes=(
            "Brahmagupta used Shunya for the intuitive zero: 'Shunya - Shunya = Shunya'. "
            "This is the intuitive/philosophical concept, not a positional numeral. "
            "The paper argues Sifr is NOT a translation of Shunya."
        ),
    )

    # The "Indian origin" school treats Sifr as a translation of Shunya, then uses that
    # link to argue Arabic zero came from India. Boucenna disputes the linguistic step.
    assert sifr.pre_existed_zero is True
    assert shunya.pre_existed_zero is True
    # Both words existed before the numeral zero — Sifr's pre-existence undermines
    # the borrowing hypothesis.


# ── Positional Value vs Symbol Shape — Cajori's Distinction ──────────────────

@dataclass(frozen=True)
class HistoriographicQuestion:
    """§1 — Cajori's framing separates two often-conflated debates."""
    question:    str
    answer:      str
    relevant_to_paper: bool


def test_example_cajori_framing() -> None:
    """§1 — The paper is about shape/form of numerals, not about who invented positional value."""
    positional_value = HistoriographicQuestion(
        question="Who first used local (positional) value in a decimal numeral system?",
        answer=(
            "Babylonians used positional value much earlier than Hindus or Arabs (Cantor 1907). "
            "Maya also used positional value independently."
        ),
        relevant_to_paper=False,  # out of scope; paper is about glyph shapes
    )

    glyph_shapes = HistoriographicQuestion(
        question="What is the origin of the shapes (forms) of our ten numeral symbols?",
        answer=(
            "Boucenna argues: Ghubari numerals, derived from Arabic letter initial forms "
            "weighted by Abjad values. Western Europe received these via Iberian transmission."
        ),
        relevant_to_paper=True,
    )

    assert positional_value.relevant_to_paper is False
    assert glyph_shapes.relevant_to_paper     is True

    # The Indian-origin school conflates glyph shape with positional-value invention.
    # The paper's contribution is insisting these are separate questions.


# ── Transmission Route Implied by Glyph Evidence ─────────────────────────────

@dataclass(frozen=True)
class TransmissionNode:
    """A culture or region in the chain of numeral transmission."""
    name:       str
    era:        str
    glyph_set:  str   # which family of numeral glyphs was in use
    notes:      str


def test_example_transmission_chain() -> None:
    """§1, §2.2 — The glyph-shape evidence points to Ghubari origin, not Indian."""
    chain: list[TransmissionNode] = [
        TransmissionNode(
            name="Arabo-Islamic Maghreb",
            era="Medieval (pre-867 AD plausibly)",
            glyph_set="Ghubari",
            notes=(
                "Manuscript 'Kitab khalil bni Ishak El Maliki' (19th-c. Algerian copy) "
                "shows Ghubari numerals in mixed pagination. Boucenna 2006 decoded shapes "
                "from Abjad letter initials."
            ),
        ),
        TransmissionNode(
            name="Iberian Peninsula / Al-Andalus",
            era="Medieval",
            glyph_set="Ghubari → early European",
            notes=(
                "Old European versions show the same 4/5 ordering used in Maghreb and Spain "
                "(Hill 1999, Kunitzsch 2005). European forms descended from Ghubari, not Mashriki."
            ),
        ),
        TransmissionNode(
            name="India",
            era="Earliest reliable positional-zero inscription: 867 AD (Cajori 1919)",
            glyph_set="Unknown / distinct",
            notes=(
                "Brahmagupta (628 AD) used Shunya for intuitive zero. "
                "Positional numeral zero in India attested only from 867 AD — later than "
                "Arabo-Islamic usage. Paper disputes Indian origin of Western glyph shapes."
            ),
        ),
    ]

    assert chain[0].glyph_set == "Ghubari"
    assert "867" in chain[2].era   # the key date Cajori identified for Indian positional zero


# ── Historiographic Error Pattern ────────────────────────────────────────────

def test_example_conflation_pattern() -> None:
    """§2, Conclusion — The paper catalogues the logical moves it disputes."""
    # The paper describes an argument structure used by the "Indian origin" school:
    conflations: list[tuple[str, str]] = [
        (
            "Brahmagupta's 'Shunya' (intuitive zero, 628 AD)",
            "The numeral zero symbol '0' (positional placeholder)",
        ),
        (
            "Indian mathematical knowledge (arithmetic, algebra)",
            "Origin of numeral glyph shapes",
        ),
        (
            "Sifr as translation of Shunya",
            "Sifr as independent Arabic word pre-existing zero",
        ),
        (
            "Mathematical zero (0 as algebraic identity, x/0 undefined)",
            "Intuitive zero (nothing; 0/0 = 0 by simple reasoning)",
        ),
    ]

    # Each tuple is (what historians claim are equivalent, what Boucenna says are distinct)
    assert len(conflations) == 4
    for claimed_equivalence, actual_distinction in conflations:
        assert claimed_equivalence != actual_distinction


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Babylonian two-hook zero symbol — mentioned briefly as early positional placeholder; no structural analysis in paper
# uncovered: Maya positional zero — cited as independent parallel; paper does not analyze Maya glyph forms
# uncovered: Hebrew letter correspondences in Abjad — Table 1 shows Hebrew parallels; paper treats them as corroborating evidence without deep analysis
# uncovered: Woepcke hypothesis (Indian origin via Medieval Arabic writers) — cited as opposing view; paper does not engage in depth
# uncovered: Kaye's European origin hypothesis — cited as alternative to Indian origin; also rejected implicitly
# uncovered: "sukun" diacritic comparison by al-Dani — mentioned as alternative shape-origin theory; paper treats Sad-initial hypothesis as more convincing
# uncovered: permutation of 4 and 5 in European vs Maghrebi forms — noted as corroborating Ghubari→European transmission; not analyzed structurally
