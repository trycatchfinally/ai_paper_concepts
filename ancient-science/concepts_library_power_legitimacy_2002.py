"""
Erskine (1995) — "Culture and Power in Ptolemaic Egypt: The Museum and Library of Alexandria"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar


class AcquisitionMethod(Enum):
    """How the Ptolemies obtained scrolls for the Library (pp. 38–40)."""
    PURCHASE      = "purchase"          # buying books at markets in Athens, Rhodes
    SHIP_SEIZURE  = "ship_seizure"      # confiscating books from docked vessels
    DIPLOMATIC    = "diplomatic"        # tricking or pressuring foreign states
    GIFT          = "gift"              # donations or exchanges


@dataclass
class Scroll:
    title: str
    author: str
    original: bool = True             # True = original manuscript; False = copy
    provenance: str = ""              # e.g. "from the ships"


@dataclass
class Library:
    """The Great Library at Alexandria — state apparatus for cultural monopoly."""
    scrolls: list[Scroll] = field(default_factory=list)
    # paper argues collection may have reached ~500,000 scrolls (disputed)

    def acquire(self, scroll: Scroll, method: AcquisitionMethod) -> None:
        """Model the Library's voracious acquisition strategy (pp. 39–40)."""
        if method == AcquisitionMethod.SHIP_SEIZURE:
            # keep original, return copy — "from the ships" label applied
            copy = Scroll(scroll.title, scroll.author, original=False,
                          provenance="from the ships")
            self.scrolls.append(copy)
            # original stays; scroll returned to owner is a copy
        else:
            self.scrolls.append(scroll)

    def catalogue_by_genre(self) -> dict[str, list[Scroll]]:
        """
        Callimachus' Pinakes — genre-based organisation of Greek authors (p. 46).
        The Pinakes was ~120 volumes: orators, philosophers, lyric poets, etc.
        """
        genres: dict[str, list[Scroll]] = {}
        for s in self.scrolls:
            # In the real Pinakes, each entry had: author name, short bio, titles, line counts.
            # Here we stub genre by author as a placeholder.
            genres.setdefault(s.author, []).append(s)
        return genres


@dataclass
class Museum:
    """
    The Mouseion — scholarly community inside the palace complex (Strabo 17.793–4).
    Combined religious shrine of the Muses, dining hall, covered walkway, exedra.
    Members were state-funded; a royal-appointed priest presided.
    """
    members: list[str] = field(default_factory=list)
    library: Library = field(default_factory=Library)

    def produce_edition(self, text: str) -> str:
        """
        Alexandrian editors produced 'definitive' editions of Homer, tragedians.
        Zenodotus (first librarian) → Aristarchus — successive scholarly recensions.
        """
        return f"[critical edition of {text} by Museum scholars]"


@dataclass
class PtolemaicDynasty:
    """
    Dynasty whose cultural investments were instruments of legitimacy (pp. 41–46).

    Three functions the Library/Museum served:
      1. Dynastic link to Alexander (Aristotle taught Alexander; Aristotle modelled Library).
      2. Cultural continuity for Greek diaspora in Egypt.
      3. Assertion of Greek superiority over native Egyptians.
    """
    ruler: str
    museum: Museum = field(default_factory=Museum)

    def legitimacy_score(self) -> dict[str, float]:
        """
        Rough model: each cultural institution adds to legitimacy across three axes.
        Paper's argument — the Library was not 'simple academic exercise' but politics (p. 46).
        """
        scroll_count: float = float(len(self.museum.library.scrolls))
        return {
            "alexander_link":   min(1.0, scroll_count / 500_000),   # Aristotelian prestige
            "greek_identity":   min(1.0, scroll_count / 300_000),   # cultural continuity
            "imperial_control": min(1.0, scroll_count / 200_000),   # monopoly on Greek texts
        }


class CulturalWar:
    """
    Alexandria vs. Pergamum — second-century rivalry (pp. 44–46).
    Ptolemies: banned papyrus export, imprisoned Aristophanes of Byzantium.
    Pergamum: invented parchment as papyrus substitute.
    """

    @staticmethod
    def papyrus_embargo(target: str) -> str:
        # Pliny N.H. 13.70 — Ptolemies banned papyrus export to Pergamum
        return f"Papyrus export to {target} blocked; {target} resorts to parchment."

    @staticmethod
    def poach_librarian(librarian: str) -> str:
        # Aristophanes of Byzantium arrested before he could leave for Pergamum (p. 45)
        return f"{librarian} intercepted; imprisoned in Alexandria."


def test_example_acquisition() -> None:
    lib = Library()
    sophocles = Scroll("Tragedies", "Sophocles", original=True, provenance="Athens")
    lib.acquire(sophocles, AcquisitionMethod.DIPLOMATIC)
    # Ptolemy kept originals, returned inferior copies to Athens (Galen, CMG 5.10.2.1)
    assert any(s.author == "Sophocles" for s in lib.scrolls)


def test_example_dynasty_legitimacy() -> None:
    museum = Museum(members=["Callimachus", "Eratosthenes", "Aristarchus"])
    dynasty = PtolemaicDynasty(ruler="Ptolemy II Philadelphos", museum=museum)
    scores = dynasty.legitimacy_score()
    # without scrolls all scores are 0 — institution must be filled to produce legitimacy
    assert all(v == 0.0 for v in scores.values())


def test_example_cultural_war() -> None:
    result = CulturalWar.papyrus_embargo("Pergamum")
    assert "parchment" in result
    arrest = CulturalWar.poach_librarian("Aristophanes of Byzantium")
    assert "imprisoned" in arrest


# uncovered: Dionysian procession analysis — primarily rhetorical/visual evidence, not structural
# uncovered: Callimachus' Pinakes in full — 25 fragments survive; reconstruction would be speculative
# uncovered: Timon of Phlius' critique — literary invective, minimal structural content
