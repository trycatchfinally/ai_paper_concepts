"""
Berti & Costa (2009) — "The Ancient Library of Alexandria: A Model for Classical
Scholarship in the Age of Million Book Libraries"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class PinaxCategory(Enum):
    """
    Categories used by Callimachus in his Pinakes (§3).
    Full title: 'Tables of those who distinguished themselves in all branches of learning.'
    120 volumes; only 25 fragments survive.
    """
    ORATORY         = "oratory"
    HISTORY         = "history"
    LAWS            = "laws"
    PHILOSOPHY      = "philosophy"
    MISCELLANEOUS   = "miscellaneous"   # includes cookbooks
    MEDICINE        = "medicine"
    LYRIC_POETRY    = "lyric_poetry"
    TRAGEDY         = "tragedy"


@dataclass
class PinaxEntry:
    """
    One entry in Callimachus' Pinakes (§3).
    Each entry contained: author name (alphabetical within class), short biography,
    title list, first words of each work, and total line count.
    """
    author: str
    category: PinaxCategory
    biography_note: str = ""
    works: list[tuple[str, int]] = field(default_factory=list)
    # works: list of (title, line_count)

    def add_work(self, title: str, line_count: int) -> None:
        self.works.append((title, line_count))

    def total_lines(self) -> int:
        return sum(lc for _, lc in self.works)


@dataclass
class Pinakes:
    """
    Callimachus' bio-bibliographical survey — the first comprehensive catalogue
    of Greek literature (§3). Not merely a shelf catalogue; involved literary criticism.
    """
    entries: list[PinaxEntry] = field(default_factory=list)

    def add_entry(self, entry: PinaxEntry) -> None:
        self.entries.append(entry)

    def lookup_author(self, author: str) -> Optional[PinaxEntry]:
        for e in self.entries:
            if e.author.lower() == author.lower():
                return e
        return None

    def entries_by_category(self, cat: PinaxCategory) -> list[PinaxEntry]:
        return [e for e in self.entries if e.category == cat]

    def alphabetical_within_category(self, cat: PinaxCategory) -> list[PinaxEntry]:
        # Callimachus arranged authors alphabetically within each class (§3)
        return sorted(self.entries_by_category(cat), key=lambda e: e.author)


class LibraryFate(Enum):
    """
    Possible mechanisms of library destruction (§4 — 'Final remarks').
    Bagnall's thesis: loss by attrition is more likely than dramatic burning.
    """
    FIRE           = "fire"             # Caesar's fire (40,000 scrolls per Seneca)
    ARAB_CONQUEST  = "arab_conquest"    # Caliph Umar legend — considered mythical
    ATTRITION      = "attrition"        # Bagnall: 'loss by consumption' — most plausible
    NEGLECT        = "neglect"          # end of institutional support, no new copies
    MEDIA_SHIFT    = "media_shift"      # papyrus → codex transition without re-copying


@dataclass
class ScrollCollection:
    """
    Models the Alexandrian library as a living system that can die by consumption (§4).
    Ancient figures: 40,000 (Seneca) to 700,000 (Aulus Gellius); Bagnall's estimate: ~31,250.
    """
    scrolls: dict[str, list[str]] = field(default_factory=dict)
    # scrolls: {author: [title, ...]}

    def size(self) -> int:
        return sum(len(titles) for titles in self.scrolls.values())

    def summarise(self, author: str) -> None:
        """
        Model of how texts shrank over centuries: original → epitome → epitome of epitome.
        Philochoros' Atthis (17 volumes) → summarised twice → finally unavailable in Alexandria
        by 2nd c. AD (§4, example of Harpocration).
        """
        if author in self.scrolls:
            # replace all works with a single epitome
            self.scrolls[author] = [f"epitome of {t}" for t in self.scrolls[author][:1]]

    def lose_by_attrition(self, rate: float) -> None:
        """
        Simulate gradual loss when nobody re-copies unpopular works.
        rate: fraction of titles removed this generation.
        """
        import random
        for author in list(self.scrolls):
            titles = self.scrolls[author]
            keep = max(0, int(len(titles) * (1.0 - rate)))
            self.scrolls[author] = random.sample(titles, keep)
            if not self.scrolls[author]:
                del self.scrolls[author]


@dataclass
class Museum:
    """
    The Mouseion — collaborative scholarly community (§2).
    Pfeiffer: 'general phenomena require general explanations.'
    Key insight: collaboration is a necessary (not merely sufficient) condition
    for maintaining advanced scholarship (§4 — Russo, 'The Forgotten Revolution').
    """
    members: list[str] = field(default_factory=list)
    library: ScrollCollection = field(default_factory=ScrollCollection)
    active: bool = True

    def add_member(self, name: str) -> None:
        self.members.append(name)

    def produce_scholarship(self) -> list[str]:
        """
        Active Museum: scientists, poets, historians, grammarians work side by side.
        Paper cites Eratosthenes as exemplar: mathematician, geographer, poet, critic.
        """
        if not self.active:
            return []  # after closure, even existing texts become unreadable (Russo)
        return [f"{m}: new work" for m in self.members]

    def close(self) -> None:
        """
        When the community dissolved, knowledge became inaccessible (§4).
        Russo (2004): new generation of isolated scholars could no longer understand
        the masters' writings — loss through incomprehension, not fire.
        """
        self.active = False


def bagnall_estimate(known_authors_to_300bc: int, avg_rolls_per_author: int) -> int:
    """
    Bagnall (2002) reconstruction of plausible Library size.
    If avg_rolls_per_author = 50 (high estimate) and known_authors ~ 625,
    total = 31,250 rolls — far below the ancient 500,000 figure.
    The paper uses this to argue Library size was mythologised (§2).
    """
    return known_authors_to_300bc * avg_rolls_per_author


def test_example_pinakes_lookup() -> None:
    pinakes = Pinakes()
    homer = PinaxEntry("Homer", PinaxCategory.LYRIC_POETRY, biography_note="legendary poet")
    homer.add_work("Iliad", 15_693)
    homer.add_work("Odyssey", 12_110)
    pinakes.add_entry(homer)
    result = pinakes.lookup_author("homer")
    assert result is not None
    assert result.total_lines() == 15_693 + 12_110


def test_example_attrition() -> None:
    lib = ScrollCollection()
    lib.scrolls["Philochoros"] = ["Atthis vol.1", "Atthis vol.2",
                                   "Atthis vol.3", "Atthis vol.4"]
    lib.summarise("Philochoros")
    # after summarisation only one epitome survives
    assert len(lib.scrolls["Philochoros"]) == 1


def test_example_bagnall() -> None:
    estimate = bagnall_estimate(625, 50)
    assert estimate == 31_250


def test_example_museum_closure() -> None:
    m = Museum(members=["Eratosthenes", "Aristarchus", "Didymos"])
    m.active = True
    assert len(m.produce_scholarship()) == 3
    m.close()
    assert m.produce_scholarship() == []


# uncovered: Borges' poetic argument for library regeneration — literary analysis, not structural
# uncovered: Serapeum (daughter library) — too little evidence to model independently
# uncovered: Septuagint translation story (Letter of Aristeas) — primarily a political narrative
