"""
Rocher (1994) — "Orality and Textuality in the Indian Context"
Sino-Platonic Papers 49, University of Pennsylvania.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, NamedTuple


# ── Transmission modes ────────────────────────────────────────────────────────

class TransmissionMode(Enum):
    ORAL  = auto()   # guru → shishya, mouth to ear; primary mode before script
    WRITTEN = auto() # manuscript, copper plate, printed edition
    BOTH  = auto()   # coexisting in tension; paper's central argument


@dataclass
class TextualGenre:
    """
    Each Sanskrit literary genre has its own orality/textuality profile.
    Rocher's core claim: no single explanation covers all genres (Introduction).
    """
    name: str
    primary_mode: TransmissionMode
    reason_for_oral: str           # why oral persisted even after script existed
    practical_function: str        # how the text is used in real life


def test_example_genre_profiles() -> None:
    genres = [
        TextualGenre(
            name="Vedic samhitas",
            primary_mode=TransmissionMode.ORAL,
            # Sec. "The Vedas": correct recitation is ritual efficacy; wrong accent
            # can ruin the sacrifice (Paniniyas-iksha verse 52, quoted p. 6)
            reason_for_oral="phonetic precision required; writing cannot convey accent",
            practical_function="recited by priests in yajnas (sacrifices)",
        ),
        TextualGenre(
            name="Sanskrit belles-lettres",
            primary_mode=TransmissionMode.ORAL,
            # Sec. "Belles-lettres": Sanskrit is devavani "language of the gods";
            # pure sound carries aesthetic/devotional value independent of meaning
            reason_for_oral="sacred sound aesthetics; bliss of hearing Sanskrit",
            practical_function="recited from memory; 'read' means 'can recite'",
        ),
        TextualGenre(
            name="Panini's Ashtadhyayi",
            primary_mode=TransmissionMode.ORAL,
            # Sec. "Grammatical Texts": grammar's own sigla are cross-referenced
            # across 4000 sutras; impossible to use via index lookup in real time
            reason_for_oral="compressed sigla unusable without instant recall",
            practical_function="called up from memory bank to parse/generate Sanskrit",
        ),
        TextualGenre(
            name="Sanskrit kosas (lexica)",
            primary_mode=TransmissionMode.ORAL,
            # Sec. "Lexicography": kosas arranged topically not alphabetically;
            # Colebrooke added alphabetical index 1808 for Western users (p. 14)
            reason_for_oral="topical arrangement unusable without memorization",
            practical_function="pandit recalls verses to gloss rare poetic words",
        ),
        TextualGenre(
            name="Puranas",
            primary_mode=TransmissionMode.BOTH,
            # Sec. "The Puranas": printed texts are frozen snapshots of fluid oral
            # bard (Pauranika) tradition; different at every performance
            reason_for_oral="living bard tradition predates and exceeds manuscripts",
            practical_function="Pauranika storytellers travel village to village",
        ),
        TextualGenre(
            name="Dharmashastra law books",
            primary_mode=TransmissionMode.BOTH,
            # Sec. "The Law Books": Megasthenes (300 BCE) found no written laws in
            # courts; Bouchet (1714 CE) same observation — oral maxims governed
            reason_for_oral="legal practice ran on caste-specific oral maxims",
            practical_function="scholarly receptacle of all dharma variants; not used in courts",
        ),
    ]
    assert len(genres) == 6


# ── Mnemotechnic devices for Vedic recitation ─────────────────────────────────

class PadaMode(Enum):
    """
    Recitation styles taught to ensure phonetically perfect Vedic transmission.
    Sec. "The Vedas", p. 8 — progressive recitation (kramapatha) and word-by-word
    (padapatha) force the student to reconstruct sandhi rules from memory.
    """
    SAMHITA  = "continuous text with sandhi"   # natural spoken form
    PADA     = "word by word without sandhi"    # padapatha — isolates each word
    KRAMA    = "overlapping bigrams: 1-2 2-3 3-4"  # kramapath — pair-stepping
    # Eight further combinations exist (vikritis) of increasing complexity (p. 8)


def apply_pada_patha(mantra: list[str]) -> list[str]:
    """
    Decompose a continuous mantra into padapatha form.
    Each word is spoken in isolation — euphonic combinations (sandhi) removed.
    Real Vedic sandhi is phonologically complex; this models the structure only.
    """
    return list(mantra)  # identity: words already isolated in our representation


def apply_krama_patha(mantra: list[str]) -> list[tuple[str, str]]:
    """
    Kramapath: pairs each word with the next — 1-2, 2-3, 3-4, ...
    Forces the student to interiorize adjacency relationships independently
    of the full sequence, making dropout-and-recovery much harder.
    Sec. "The Vedas", p. 8.
    """
    return [(mantra[i], mantra[i + 1]) for i in range(len(mantra) - 1)]


def test_example_mnemotechnic_devices() -> None:
    sample = ["dharma", "ksetre", "kuru", "ksetre"]  # opening of Bhagavadgita (p. 1)
    pairs = apply_krama_patha(sample)
    assert pairs[0] == ("dharma", "ksetre")
    assert pairs[-1] == ("kuru", "ksetre")
    words = apply_pada_patha(sample)
    assert words == sample   # padapatha is isolation; sandhi elided in model


# ── Sound-first learning: sabda before artha ──────────────────────────────────

@dataclass
class MemorizationStage:
    """
    Indian pedagogy separates sabda "sound" from artha "meaning".
    Rocher's anecdote: five-year-old recites Bhagavadgita perfectly in Sanskrit
    he does not understand (p. 1-2). Meaning is taught later, if at all.
    Sec. "The Vedas", p. 9: some priests never learn the meaning.
    """
    stage: int
    content: str          # what is acquired at this stage
    understanding: bool   # artha is not required


def test_example_sabda_before_artha() -> None:
    stages = [
        MemorizationStage(1, "exact phonetic sequence (sabda)", understanding=False),
        MemorizationStage(2, "accent placement (svara)", understanding=False),
        MemorizationStage(3, "facial expression / bodily posture during recitation", understanding=False),
        MemorizationStage(4, "meaning (artha) — optional, taught later", understanding=True),
    ]
    assert not stages[0].understanding
    assert stages[-1].understanding


# ── Paninian grammar: compressed sigla as a memory-indexed lookup table ───────

class PaniniSymbol(NamedTuple):
    """
    Panini's Ashtadhyayi replaces descriptive grammatical terms with brief sigla.
    The sivasutras (14 metalinguistic markers) let him reference any phoneme set
    by quoting first + final marker: ik = i u r l, ac = all vowels+diphthongs.
    Sec. "Grammatical Texts", p. 11-12.
    """
    sigil: str      # e.g. "ak", "ac", "lat", "lan"
    expansion: str  # what the sigil expands to (known by memorization)
    section: str    # sutra number or sivasutra position where defined


def paninian_lookup(sigil: str, memory: dict[str, PaniniSymbol]) -> str | None:
    """
    Western approach: alphabetical index → search → cross-reference.
    Indian approach: sigil → instant recall from memorized grammar.
    Rocher, p. 12: the Indian way is 'undoubtedly the easiest and most efficient.'
    """
    sym = memory.get(sigil)
    return sym.expansion if sym else None


def test_example_paninian_grammar() -> None:
    memory: dict[str, PaniniSymbol] = {
        "ak": PaniniSymbol("ak", "short and long vowels (i u r l)", "sivasutra"),
        "ac": PaniniSymbol("ac", "vowels and diphthongs", "sivasutra"),
        "lat": PaniniSymbol("lat", "present tense (primary endings)", "3.2.123"),
        "lan": PaniniSymbol("lan", "imperfect tense (secondary endings)", "3.2.111"),
    }
    assert paninian_lookup("lat", memory) == "present tense (primary endings)"
    assert paninian_lookup("zzz", memory) is None


# ── Self-exemplifying prosodic definitions ────────────────────────────────────

@dataclass
class MeterDefinition:
    """
    Sanskrit prosodists use eight symbols (ya ra ta bha ja sa ma na) for all
    three-syllable foot patterns. A meter's definition is itself composed in
    that meter — memorizing the definition internalizes the cadence simultaneously.
    Sec. "Prosody", p. 16: definition of vasantatilaka is written in vasantatilaka.
    """
    name: str
    symbol_sequence: str   # e.g. "ta bha ja ja ga ga" for vasantatilaka
    syllables_per_quarter: int
    self_exemplifying: bool   # True when definition is itself in the defined meter


def test_example_self_exemplifying_definition() -> None:
    vasantatilaka = MeterDefinition(
        name="vasantatilaka",
        # "ukta vasantatilaka tabhajau jagau gah" — 14-syllable quarters (p. 16)
        symbol_sequence="ta bha ja ja ga ga",
        syllables_per_quarter=14,
        self_exemplifying=True,   # the definition verse is itself in vasantatilaka
    )
    anustubh = MeterDefinition(
        name="anustubh (sloka)",
        # 4 x 8 syllables; free first half, constrained second half (p. 15)
        symbol_sequence="free free free free short long long x",
        syllables_per_quarter=8,
        self_exemplifying=False,
    )
    assert vasantatilaka.self_exemplifying
    assert not anustubh.self_exemplifying


# ── Oral law practice vs. written Dharmashastra ───────────────────────────────

class LegalChannel(Enum):
    """
    Rocher's key distinction for dharmashastra (Sec. "The Law Books"):
    two parallel tracks that barely interact until British colonial courts force
    the written texts into practical use (Jones's Manu translation, 1794, p. 21).
    """
    ORAL_MAXIM    = "vernacular proverb/quatrain transmitted father-to-son within caste"
    WRITTEN_SASTRA = "Sanskrit dharmashastra; scholarly receptacle of all regional variants"


@dataclass
class LegalRule:
    channel: LegalChannel
    content: str          # the legal proposition
    scope: str            # who it actually governs
    language: str         # oral = vernacular; written = Sanskrit


def test_example_dual_legal_channels() -> None:
    # Manu 9.104-112 contains three contradictory inheritance rules (p. 21):
    manu_equal = LegalRule(
        channel=LegalChannel.WRITTEN_SASTRA,
        content="sons divide paternal property equally (Manu 9.104)",
        scope="every Hindu — theoretical; actually applied by specific communities",
        language="Sanskrit",
    )
    manu_eldest_all = LegalRule(
        channel=LegalChannel.WRITTEN_SASTRA,
        content="eldest son takes everything (Manu 9.105)",
        scope="every Hindu — but contradicts 9.104",
        language="Sanskrit",
    )
    oral_rule = LegalRule(
        channel=LegalChannel.ORAL_MAXIM,
        # Bouchet (1714): "maxims," "proverbs," "quatrains" in vernacular (p. 22)
        content="caste-specific inheritance custom transmitted as sloka",
        scope="specific caste or sub-caste in a specific region",
        language="vernacular (Tamil, Marathi, etc.)",
    )
    # Written text contains contradictions because it is a receptacle of all
    # regional dharma variants, not a uniform code for the courts.
    sastra_rules = [manu_equal, manu_eldest_all]
    assert all(r.channel == LegalChannel.WRITTEN_SASTRA for r in sastra_rules)
    assert oral_rule.channel == LegalChannel.ORAL_MAXIM


# ── Puranic oral tradition vs. stemma codicum fallacy ─────────────────────────

@dataclass
class BardicPerformance:
    """
    Pauranikas (wandering bards) narrate Puranic stories village to village.
    Each performance varies with audience negotiation (Lord 1960, cited p. 19).
    Rocher's critique: text-critical scholarship treats Purana manuscripts as
    if they were different copies of a single archetype — the stemma codicum error.
    Sec. "The Puranas", p. 18-20.
    """
    bard_id: str
    story_name: str
    days_of_performance: int   # negotiated with audience mid-first-recital (p. 19)
    variant_details: list[str] = field(default_factory=list)


def reconstruct_archetype_fallacy(
    manuscript_versions: list[str],
) -> str:
    """
    European philologists (Kirfel 1927, p. 20) applied stemma codicum to Puranas:
    treat variant manuscripts as divergent copies of a lost original.
    Rocher's critique: each manuscript is a written snapshot of ONE bard's ONE
    performance, not a corrupt copy of a shared textual original. The 'archetype'
    never existed as a text.
    """
    # The fallacy: returning any single version as "the" original.
    # In practice, all versions are equally authoritative oral variants.
    return manuscript_versions[0] if manuscript_versions else ""


def test_example_puranic_oral_variance() -> None:
    performance_a = BardicPerformance(
        bard_id="pauranika_north",
        story_name="creation_of_world",
        days_of_performance=7,
        variant_details=["Brahma creates from navel lotus", "no flood motif"],
    )
    performance_b = BardicPerformance(
        bard_id="pauranika_south",
        story_name="creation_of_world",
        days_of_performance=3,      # audience paid for fewer days
        variant_details=["Brahma creates from navel lotus", "includes flood"],
    )
    # Both are legitimate; neither is a corruption of the other.
    assert performance_a.story_name == performance_b.story_name
    assert performance_a.variant_details != performance_b.variant_details


# ── Secrecy argument: refuted as sole explanation ─────────────────────────────

class OralPersistenceReason(Enum):
    """
    Rocher surveys reasons scholars have given for Indian oral persistence.
    Sec. "The Vedas", p. 4-6: secrecy is real but insufficient as sole cause.
    """
    SECRECY             = "brahmans withheld Veda from outsiders/shudras/women"
    PHONETIC_PRECISION  = "correct accent is ritual efficacy; books cannot convey it"
    SACRED_SOUND        = "Sanskrit sound is intrinsically valuable; devavani"
    FUNCTIONAL_NECESSITY = "grammar/lexica unusable without memorized instant recall"
    SOCIAL_EXCLUSION    = "shudras and women excluded from Vedic initiation (upanayana)"


def test_example_multi_causal_orality() -> None:
    veda_reasons = {
        OralPersistenceReason.SECRECY,
        OralPersistenceReason.PHONETIC_PRECISION,
        OralPersistenceReason.SOCIAL_EXCLUSION,
    }
    grammar_reasons = {OralPersistenceReason.FUNCTIONAL_NECESSITY}
    belles_lettres_reasons = {OralPersistenceReason.SACRED_SOUND}
    # Rocher's point: each genre requires a different causal account.
    assert veda_reasons != grammar_reasons
    assert not grammar_reasons & belles_lettres_reasons


# ── Bahushruta: "well-heard" as cultural literacy metric ─────────────────────

def literacy_metric(tradition: str) -> str:
    """
    Western: "well-read" = has read many books.
    Indian: bahushruta = "well-heard, having heard much" (Sec. "Belles-lettres", p. 11).
    The Sanskrit equivalent of literacy is an oral/aural achievement.
    """
    mapping: dict[str, str] = {
        "Western": "well-read (has read many books)",
        "Indian":  "bahushruta (has heard/memorized much Sanskrit)",
    }
    return mapping.get(tradition, "unknown")


def test_example_bahushruta() -> None:
    assert "bahushruta" in literacy_metric("Indian")
    assert "read" in literacy_metric("Western")


# ── Knowledge as callable function vs. indexed file ───────────────────────────

def western_grammar_lookup(
    index: dict[str, str],
    query: str,
) -> str | None:
    """
    Western approach (Bohtlingk's edition with alphabetical indices):
    navigate the grammar as an external reference, looked up on demand.
    Slow, occasionally frustrating (Rocher, p. 12).
    """
    return index.get(query)


def indian_grammar_recall(
    memory_bank: Callable[[str], str | None],
    query: str,
) -> str | None:
    """
    Indian approach: grammar is fully interiorized; any rule is called up
    immediately as a function of memory, not fetched from an external store.
    Rocher, p. 12: 'calls up whatever information one needs, immediately,
    from one's memory bank.'
    The memory bank is the trained human pandit.
    """
    return memory_bank(query)


def test_example_memory_as_compute() -> None:
    index = {"lat": "present tense", "lan": "imperfect"}
    assert western_grammar_lookup(index, "lat") == "present tense"

    def trained_pandit(q: str) -> str | None:
        return {"lat": "present tense", "lan": "imperfect"}.get(q)
    assert indian_grammar_recall(trained_pandit, "lan") == "imperfect"
    assert indian_grammar_recall(trained_pandit, "lrt") is None


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Megasthenes Indica fragment — primary-source Greek account of Indian
#            unwritten law (300 BCE); textual/historical rather than structural
# uncovered: Bouchet letter detail — Jesuit missionary's 1714 account of Hindu
#            legal practice; extended quotation, no computable structure
# uncovered: 18 major / 18 minor Puranas taxonomy — cataloguing exercise, not
#            a conceptual contribution of the paper
# uncovered: Siebert's Mahabhashya / Katyayana varttikas — referenced only as
#            supplementary grammar texts; not analyzed in the paper
# uncovered: Indus Valley script discontinuity — paper explicitly sets this aside
#            as outside scope (p. 3)
