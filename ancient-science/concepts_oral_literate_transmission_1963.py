"""
Goody & Watt (1963) — "The Consequences of Literacy"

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
import numpy as np


# ── Section I: Cultural Transmission in Non-Literate Societies ────────────────

class StorageMode(Enum):
    ORAL   = "oral"    # §I: stored only in human memory; transmitted face-to-face
    WRITTEN = "written" # §II: stored in external records; transmitted across time/space


@dataclass
class CulturalItem:
    """A single element of the cultural repertoire — §I taxonomy."""
    content: str
    social_relevance: float           # §I: homeostatic pressure to retain (0–1)
    storage_mode: StorageMode = StorageMode.ORAL


def test_example_cultural_heritage_components() -> None:
    """§I: three items passed between generations."""
    material_plant = CulturalItem("agricultural tools", social_relevance=1.0)
    customary_ways = CulturalItem("child-rearing practices", social_relevance=0.9)
    verbal_symbols = CulturalItem("categories of time and space", social_relevance=0.8)
    assert material_plant.storage_mode == StorageMode.ORAL   # non-literate default
    assert verbal_symbols.storage_mode == StorageMode.ORAL


# ── Section I: Homeostatic Organisation ──────────────────────────────────────

@dataclass
class OralTradition:
    """
    §I: The cultural tradition in non-literate society is homeostatic —
    it self-regulates by forgetting and transforming items that lose social relevance,
    analogous to physiological homeostasis.
    """
    items: list[CulturalItem] = field(default_factory=list)
    relevance_threshold: float = 0.3   # §I: items below this are pruned ("forgetting")

    def transmit(self, relevance_decay: float = 0.1) -> "OralTradition":
        """
        One generation of oral transmission.
        §I: Bartlett's 'effort after meaning' — memory mediates and adjusts the tradition
        toward present social needs; irrelevant elements are forgotten.
        """
        survivors = [
            CulturalItem(item.content, max(0.0, item.social_relevance - relevance_decay))
            for item in self.items
            if item.social_relevance - relevance_decay >= self.relevance_threshold
        ]
        return OralTradition(survivors, self.relevance_threshold)


def test_example_homeostatic_forgetting() -> None:
    """§I: oral tradition prunes low-relevance items across generations."""
    tradition = OralTradition(items=[
        CulturalItem("myth of the founding ancestor", social_relevance=0.8),
        CulturalItem("obsolete deity no longer worshipped", social_relevance=0.2),
    ])
    next_gen = tradition.transmit(relevance_decay=0.1)
    contents = [i.content for i in next_gen.items]
    assert "myth of the founding ancestor" in contents
    # obsolete deity drops below threshold — §I "structural amnesia"
    assert "obsolete deity no longer worshipped" not in contents


# ── Section I: Structural Amnesia and Genealogical Telescoping ────────────────

@dataclass
class Genealogy:
    """
    §I: Genealogies in oral cultures serve as mnemonics for social relations
    (Malinowski's 'charters'), not as faithful historical records.
    Barnes called the pruning process 'structural amnesia'.
    """
    generations: list[list[str]]   # outer = depth; inner = names at each depth

    @property
    def depth(self) -> int:
        return len(self.generations)

    def telescope(self, population_target: int) -> "Genealogy":
        """
        §I: As living population remains roughly constant, genealogy must shrink.
        Names of defunct or merged divisions are silently dropped.
        Tiv and Gonja examples — Gonja founder credited with 7 sons → 5 after two
        divisions merged or disappeared.
        """
        # flatten all names; keep enough leading generations to cover population
        flat = [name for gen in self.generations for name in gen]
        kept = flat[:population_target]
        # pack back into single-name generations for simplicity
        return Genealogy([[name] for name in kept])


def test_example_genealogical_telescoping() -> None:
    """§I: Tiv and Gonja oral genealogies adjust to current political reality."""
    gonja_original = Genealogy(generations=[
        ["Ndewura Jakpa"],                                    # founder
        ["Son1", "Son2", "Son3", "Son4", "Son5", "Son6", "Son7"],  # 7 divisional chiefs
    ])
    assert gonja_original.depth == 2

    # two divisions disappear → genealogy telescopes to 5 sons
    gonja_revised = gonja_original.telescope(population_target=6)  # founder + 5 sons
    surviving_sons = gonja_revised.generations[1:]
    assert len(surviving_sons) == 5


# ── Section II: Writing Systems Taxonomy ─────────────────────────────────────

class WritingSystem(Enum):
    """
    §II: Rough hierarchy of writing complexity.
    Complexity correlates inversely with social diffusion — §II 'oligoliterate'
    vs. 'literate' societies.
    """
    PICTOGRAPHIC        = "pictographic"     # Plains Indians — concrete signs only
    LOGOGRAPHIC         = "logographic"      # Egyptian/Sumerian — word signs + phonetic aids
    SYLLABIC            = "syllabic"         # Near Eastern syllabaries 1500–1000 B.C.
    CONSONANTAL         = "consonantal"      # Semitic (Phoenician) — vowels absent
    ALPHABETIC          = "alphabetic"       # Greek — signs for both consonants and vowels


@dataclass
class WritingSystemProfile:
    system: WritingSystem
    min_signs_to_learn: int          # §II: proxy for barrier to mass literacy
    socially_diffused: bool          # §II: does majority of population participate?

    @property
    def literacy_regime(self) -> str:
        """§II: Dow's 'stunted' / 'special' / 'popular' literacy regimes."""
        if self.min_signs_to_learn >= 3000:
            return "oligoliterate"   # scribal elite only; §II Chinese example
        if self.min_signs_to_learn > 30:
            return "protoliterate"   # administrative/priestly specialists; §II Egypt/Sumer
        return "literate"            # widespread alphabetic culture; §II Greece


def test_example_writing_system_literacy_regimes() -> None:
    """§II: sign count as a proxy for the social diffusion ceiling."""
    chinese     = WritingSystemProfile(WritingSystem.LOGOGRAPHIC,  min_signs_to_learn=3000, socially_diffused=False)
    cuneiform   = WritingSystemProfile(WritingSystem.SYLLABIC,     min_signs_to_learn=600,  socially_diffused=False)
    greek_alpha = WritingSystemProfile(WritingSystem.ALPHABETIC,   min_signs_to_learn=24,   socially_diffused=True)

    assert chinese.literacy_regime     == "oligoliterate"
    assert cuneiform.literacy_regime   == "protoliterate"
    assert greek_alpha.literacy_regime == "literate"


# ── Section II: Phonetic Principle and Democratic Script ──────────────────────

def phonetic_coverage(system: WritingSystem) -> float:
    """
    §II: Fraction of speech sounds representable in the system.
    Diringer called the alphabet a 'democratic' script because its
    phonemic grounding allows anyone to encode anything speakable.
    """
    coverage: dict[WritingSystem, float] = {
        WritingSystem.PICTOGRAPHIC:  0.10,   # only nameable concrete objects
        WritingSystem.LOGOGRAPHIC:   0.50,   # logograms + some phonetic transfer
        WritingSystem.SYLLABIC:      0.75,   # closer but still sign-heavy
        WritingSystem.CONSONANTAL:   0.85,   # vowels implied; ambiguity remains (§II Ravens/Arabs)
        WritingSystem.ALPHABETIC:    1.00,   # §II: 'first comprehensively and exclusively phonetic'
    }
    return coverage[system]


def test_example_phonetic_coverage() -> None:
    """§II: only alphabetic writing achieves full, unambiguous phonemic representation."""
    assert phonetic_coverage(WritingSystem.PICTOGRAPHIC) < phonetic_coverage(WritingSystem.ALPHABETIC)
    assert phonetic_coverage(WritingSystem.ALPHABETIC) == 1.0
    # Semitic consonantal gap — §II Ravens vs. Arabs ambiguity in Hebrew text
    assert phonetic_coverage(WritingSystem.CONSONANTAL) < 1.0


# ── Section III: Literacy and the Myth–History Distinction ───────────────────

@dataclass
class CulturalRecord:
    """A narrative unit that can be oral or written."""
    content: str
    is_written: bool
    internally_consistent: bool = True


def can_coexist_without_tension(a: CulturalRecord, b: CulturalRecord) -> bool:
    """
    §III-a: In oral society, contradictory records are reconciled unconsciously
    through transmission. Writing freezes them, forcing explicit comparison.
    Thucydides' decisive myth/history distinction only possible with written fixation.
    """
    if not a.is_written and not b.is_written:
        # §I: oral transmission 'adjusts' inconsistencies — no permanent record to confront
        return True
    # once written, inconsistency becomes visible and demands resolution
    return a.internally_consistent and b.internally_consistent


def test_example_myth_history_tension() -> None:
    """§III-a: writing makes inconsistency permanent and confrontable."""
    oral_myth   = CulturalRecord("Jakpa had seven sons", is_written=False)
    oral_update = CulturalRecord("Jakpa had five sons",  is_written=False)
    # oral tradition silently reconciles — no felt contradiction
    assert can_coexist_without_tension(oral_myth, oral_update)

    written_myth   = CulturalRecord("Jakpa had seven sons", is_written=True)
    written_update = CulturalRecord("Jakpa had five sons",  is_written=True, internally_consistent=False)
    # written records cannot be silently adjusted; tension is unavoidable
    assert not can_coexist_without_tension(written_myth, written_update)


# ── Section III-b: Plato's Critique of Writing ───────────────────────────────

@dataclass
class KnowledgeTransmission:
    """§III-b: Plato's two modes of passing on understanding (Phaedrus, Seventh Letter)."""
    mode: str                   # "oral_dialectic" | "written_text"
    adapts_to_audience: bool    # §III-b: speaker varies style; text does not
    allows_questioning: bool    # §III-b: dialogue vs. fixed inscription
    depth_of_impression: float  # §III-b: 'written in the soul' vs. surface reading (0–1)

    @property
    def socrates_verdict(self) -> str:
        """§III-b: Phaedrus 275d — written words 'go on telling you the same thing for ever'."""
        if self.allows_questioning and self.adapts_to_audience:
            return "living speech — preferred for essential knowledge"
        return "mere reminder — not true wisdom (Phaedrus 274–275)"


def test_example_platonic_critique() -> None:
    """§III-b: Plato's dialectic beats writing for deep epistemic transmission."""
    oral_dialectic = KnowledgeTransmission(
        mode="oral_dialectic",
        adapts_to_audience=True,
        allows_questioning=True,
        depth_of_impression=0.9,
    )
    written_text = KnowledgeTransmission(
        mode="written_text",
        adapts_to_audience=False,
        allows_questioning=False,
        depth_of_impression=0.4,
    )
    assert "living speech" in oral_dialectic.socrates_verdict
    assert "mere reminder" in written_text.socrates_verdict
    assert oral_dialectic.depth_of_impression > written_text.depth_of_impression


# ── Section III-c: Logic and Taxonomy as Literate Cognitive Forms ─────────────

@dataclass
class CognitiveForm:
    """
    §III-c: Greek contributions that Goody & Watt tie specifically to alphabetic writing:
    formal logic and disciplinary taxonomy.
    """
    name: str
    requires_writing: bool       # §III-c: syllogism/analytics could not exist orally at scale
    separates_domains: bool      # §III-c: theology, physics, biology as distinct disciplines
    example: str


def test_example_literate_cognitive_forms() -> None:
    """§III-c: Aristotelian logic and disciplinary taxonomy as writing-dependent innovations."""
    syllogism = CognitiveForm(
        name="syllogism",
        requires_writing=True,      # §III-c: 'difficult to believe...could possibly be created in oral form'
        separates_domains=False,
        example="All mortals die; Socrates is mortal; Socrates will die.",
    )
    taxonomy = CognitiveForm(
        name="Aristotelian disciplinary taxonomy",
        requires_writing=True,
        separates_domains=True,     # §III-c: theology, physics, biology, etc.
        example="Natural science vs. ethics vs. politics — each a distinct episteme.",
    )
    # §III-c: alphabet letter as element — same word for 'letter' and 'element' in Greek
    alphabet_element_analogy = CognitiveForm(
        name="stoicheion analogy",
        requires_writing=True,
        separates_domains=False,
        example="Statesman 278: first principles : ideas :: letters : words",
    )
    assert syllogism.requires_writing
    assert taxonomy.separates_domains
    assert alphabet_element_analogy.requires_writing


# ── Section IV: Literate Culture — Accumulation Without Amnesia ───────────────

@dataclass
class CulturalRepertoire:
    """
    §IV: In literate society the corpus can only grow — no 'structural amnesia' mechanism.
    Goody & Watt: 'merely by having no system of elimination' the literate repertoire
    proliferates without limit.
    """
    items: list[str]
    storage_mode: StorageMode

    def add(self, item: str) -> None:
        self.items.append(item)       # writing accumulates; oral tradition forgets

    @property
    def individual_coverage_ratio(self) -> float:
        """
        §IV: In oral culture one person can know most of the tradition.
        In literate culture the individual's share of the total corpus
        shrinks toward zero as the corpus grows — Nietzsche's 'wandering encyclopaedias'.
        """
        if self.storage_mode == StorageMode.ORAL:
            return min(1.0, 1.0 / max(1, len(self.items) / 50))
        # literate corpus: Webster's New World had 142,000 entries — §IV
        return min(1.0, 100 / max(1, len(self.items)))


def test_example_repertoire_growth_and_coverage() -> None:
    """§IV: literate corpus grows unboundedly; individual share falls."""
    oral = CulturalRepertoire(["myth A", "myth B", "myth C"], StorageMode.ORAL)
    literate = CulturalRepertoire(list(map(str, range(142_000))), StorageMode.WRITTEN)

    assert oral.individual_coverage_ratio > literate.individual_coverage_ratio


# ── Section IV: Culture Lag and Palimpsest Identity ──────────────────────────

@dataclass
class LiterateIndividual:
    """
    §IV: In literate society the individual is a 'palimpsest' of belief layers
    from different historical periods — culture lags accumulate because
    old written strata remain accessible and binding.
    """
    belief_layers: list[tuple[int, str]]   # (historical period, belief content)

    def add_layer(self, period: int, belief: str) -> None:
        """§IV: literate culture cannot discard the past; it accumulates."""
        self.belief_layers.append((period, belief))

    @property
    def temporal_span(self) -> int:
        if not self.belief_layers:
            return 0
        periods = [p for p, _ in self.belief_layers]
        return max(periods) - min(periods)


def test_example_palimpsest_culture_lag() -> None:
    """§IV: literate individual carries beliefs across many historical periods."""
    person = LiterateIndividual(belief_layers=[])
    person.add_layer(500,  "Platonic Forms")
    person.add_layer(1200, "Scholastic theology")
    person.add_layer(1687, "Newtonian mechanics")
    person.add_layer(1859, "Darwinian evolution")
    person.add_layer(1905, "Einsteinian relativity")
    # §IV: oral society has no such depth — present collapses past
    assert person.temporal_span > 1000   # spans over a millennium of sedimented belief


# ── Section IV: Social Stratification by Literate Specialization ─────────────

def literacy_stratification_index(
    specialists: int,
    total_population: int,
    writing_system: WritingSystem,
) -> float:
    """
    §IV: Proto-literate systems create hard elite/mass barrier.
    Alphabetic systems dissolve that barrier but substitute finer-grained
    differentiation by what people have read — professional specializations.
    Returns a normalized stratification score (0 = none, 1 = maximum gulf).
    """
    base_barrier = 1.0 - phonetic_coverage(writing_system)  # higher for complex systems
    if total_population == 0:
        return 0.0
    specialist_ratio = specialists / total_population
    # alphabetic culture: barrier is low but internal differentiation multiplies
    if writing_system == WritingSystem.ALPHABETIC:
        # fine-grained specialization replaces the gross literate/illiterate divide
        return float(np.clip(1.0 - specialist_ratio, 0.0, 1.0)) * 0.5
    return float(np.clip(base_barrier + (1.0 - specialist_ratio) * base_barrier, 0.0, 1.0))


def test_example_stratification_by_writing_system() -> None:
    """§IV: logographic systems produce sharper social stratification than alphabetic."""
    chinese_index = literacy_stratification_index(
        specialists=500, total_population=1_000_000, writing_system=WritingSystem.LOGOGRAPHIC
    )
    greek_index = literacy_stratification_index(
        specialists=50_000, total_population=100_000, writing_system=WritingSystem.ALPHABETIC
    )
    # §IV: non-phonetic systems maintain a sharper barrier
    assert chinese_index > greek_index


# ── Section IV: Oral Tradition Persisting Within Literate Society ─────────────

@dataclass
class DualTraditionSociety:
    """
    §IV: Even in literate cultures, the oral tradition — face-to-face transmission
    of values in family and peer group — remains the primary mode of cultural
    orientation and often contradicts the public literate tradition.
    Margaret Mead: modern education creates 'discontinuity' that primitive education did not.
    """
    oral_orientation: str     # primary group values: family, peer group
    literate_orientation: str # school / 'high culture' literate tradition
    oral_dominant: bool       # §IV: oral converse is 'probably ... the main social influence'

    def education_tension(self) -> str:
        """§IV: school vs. street-corner society; blackboard jungle vs. primary group."""
        if self.oral_orientation != self.literate_orientation:
            return "discontinuity: literate school conflicts with oral family/peer tradition"
        return "continuity: no conflict between transmission modes"


def test_example_dual_tradition_tension() -> None:
    """§IV: school imposes literate norms onto children immersed in oral primary groups."""
    society = DualTraditionSociety(
        oral_orientation="kinship values, local vernacular, immediate experience",
        literate_orientation="abstract syllogism, disciplinary taxonomy, historical record",
        oral_dominant=True,
    )
    result = society.education_tension()
    assert "discontinuity" in result


# ── Section IV: Avoidability of Literate vs. Oral Culture ────────────────────

def cultural_avoidability(mode: StorageMode) -> str:
    """
    §IV: Oral culture cannot be avoided — every social situation immerses the
    individual in the group's patterns. Literate culture is normally a solitary,
    private activity and can simply be ignored.
    Phillpotts (Icelandic literature): printing 'makes knowledge very easy to avoid'.
    """
    if mode == StorageMode.ORAL:
        return "unavoidable: every social situation transmits the tradition"
    return "avoidable: reading is solitary; the dominant tradition is easy to bypass"


def test_example_avoidability() -> None:
    """§IV: Phillpotts' Icelandic shepherd cannot avoid the oral saga tradition."""
    assert "unavoidable" in cultural_avoidability(StorageMode.ORAL)
    assert "avoidable"   in cultural_avoidability(StorageMode.WRITTEN)


# ── Section IV: New Electronic Media as Partial Return to Oral Dynamics ───────

@dataclass
class CommunicationMedium:
    """
    §IV (closing paragraphs): radio, cinema, television share the immediacy and
    social impact of face-to-face oral culture, potentially producing a 'new kind
    of culture — less inward and individualistic than literate culture'.
    """
    name: str
    is_solitary: bool         # True → literate mode; False → approaches oral immediacy
    crosses_space_time: bool  # True → like writing; False → like oral converse

    @property
    def oral_character(self) -> float:
        """Rough proximity to oral dynamics (0 = purely literate, 1 = purely oral)."""
        score = 0.0
        if not self.is_solitary:
            score += 0.5
        if not self.crosses_space_time:
            score += 0.5
        return score


def test_example_media_oral_character() -> None:
    """§IV: broadcast media are more oral-like than reading; writing is most literate."""
    book       = CommunicationMedium("book",       is_solitary=True,  crosses_space_time=True)
    television = CommunicationMedium("television", is_solitary=False, crosses_space_time=True)
    live_talk  = CommunicationMedium("face-to-face conversation", is_solitary=False, crosses_space_time=False)

    assert live_talk.oral_character  > television.oral_character
    assert television.oral_character > book.oral_character


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Weber's formal vs. substantive rationality — paper invokes Weber §IV
#            to link literate institutions to 'formal rationality'; modelling
#            the typology would require sociological scaffolding beyond the paper's scope.
# uncovered: Whorf–Sapir linguistic relativity debate — §IV compares Whorf's
#            language-as-independent-variable view with Goody/Watt's literacy-as-
#            independent-variable view; the contrast is conceptual, not computational.
# uncovered: Specific Greek historiographical sequence (logographers → Herodotus →
#            Thucydides) — §III-a narrates this as prose argument; a timeline would
#            add little beyond what the text already conveys concisely.
# uncovered: Confucian tao-t'ung / Chinese homeostatic writing — §IV mentions
#            Granet's 'concrete thought' argument; illustrating it would require
#            a separate logographic system model beyond the paper's comparative purpose.
