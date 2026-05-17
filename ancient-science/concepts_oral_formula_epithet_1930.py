"""
Parry (1928/1930/1971) — "The Making of Homeric Verse: The Collected Papers of Milman Parry"
Edited by Adam Parry. Oxford: Clarendon Press, 1971.
Key papers: TE (L'Épithète traditionnelle, 1928), FM (Les Formules et la métrique, 1928),
            HG (The Homeric Gloss, 1928), DE (Enjambement in Homeric Verse, 1929),
            HS (Studies in Epic Technique of Oral Verse-Making I, 1930),
            HL (Studies in Epic Technique of Oral Verse-Making II, 1932),
            WF (Whole Formulaic Verses, 1933), TM (The Traditional Metaphor, 1933).

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

# ── Core Definitions ──────────────────────────────────────────────────────────

# TE §3-4: A formula is "an expression regularly used, under the same metrical
# conditions, to express a given essential idea." (TE p. 13)
# The *essential idea* is what remains after stripping all stylistic superfluity;
# e.g. the essential idea of ἠμὸς δ᾽ ἠριγένεια φάνη ῥοδοδάκτυλος Ἠώς is
# "when day broke" — the rose-fingered dawn epithet carries no additional thought.

@dataclass
class Formula:
    text: str                   # the Greek (or Serbocroatian) phrase
    essential_idea: str         # the stripped semantic core (TE p. 13)
    metrical_value: str         # e.g. "–∪∪–∪∪–" (hexameter foot pattern)
    position: str               # canonical line position: "bucolic", "penthemimeral", etc.
    use_count: int = 0          # number of attestations in Iliad + Odyssey
    source: str = "Homer"       # poet or tradition; used for cross-tradition comparison (WF)

@dataclass
class NounEpithetFormula:
    """TE Ch. 2: The noun-epithet formula is the clearest instance of the formula
    system. A proper noun + one or two epithetic words fills a fixed metrical
    slot. 'Podarkēs dios Achilleus' fills the space between the feminine caesura
    and the verse end with metrical value ∪–∪–∪∪–∪–∪."""
    noun: str                   # the noun or proper name
    epithet: str                # the qualifying epithet (adjective or substantive)
    grammatical_case: str       # nominative / genitive / accusative / dative / vocative
    metrical_value: str         # the combined foot-pattern of the formula
    formula_type: str           # "unique" or "equivalent" (see below)
    use_count: int = 0

# ── Formula Type Taxonomy ─────────────────────────────────────────────────────

# TE §4, TE pp. 17-19: Two fundamental categories based on whether a second
# formula of the same metrical value exists for the same referent.

class FormulaKind:
    UNIQUE     = "unique"      # only formula of its metrical value for this noun/person
    EQUIVALENT = "equivalent"  # one of ≥2 formulae of identical metrical value
    # Economy principle: the tradition strongly favours unique formulae —
    # a single formula per metrical slot per referent. Multiple equivalent formulae
    # for the same person in the same case are rare and mark the limit of the system.

# TE pp. 17-18: "equivalent formulae" (ταλασίφρονος ~ μεγαλήτορος for Odysseus;
# ἱπποδά-μοιο ~ ἀνδρόφονοιο for Hector). Their existence reveals where the
# system tolerated redundancy, not where a single poet chose freely.

# ── The System: Extension and Simplicity ─────────────────────────────────────

# TE p. 6-7: The proof that formulary diction is *traditional* (not a single
# poet's creation) rests on two properties of the system taken as a whole:
#   1. Extension — the system covers all referents, all grammatical cases,
#      all common metrical slots. No significant gap exists.
#   2. Simplicity — within each metrical slot, there is rarely more than one
#      formula per referent (economy). The absence of superfluity rules out
#      individual invention.

@dataclass
class FormulaSystem:
    """A complete set of noun-epithet formulae for one referent across all cases,
    demonstrating extension and simplicity (TE §4, pp. 16-19)."""
    referent: str                                         # e.g. "Achilles", "Odysseus", "Zeus"
    formulae: list[NounEpithetFormula] = field(default_factory=list)

    def unique_count(self) -> int:
        return sum(1 for f in self.formulae if f.formula_type == FormulaKind.UNIQUE)

    def equivalent_count(self) -> int:
        return sum(1 for f in self.formulae if f.formula_type == FormulaKind.EQUIVALENT)

    def extension(self) -> int:
        """Total distinct formulae across all cases — measures breadth of coverage."""
        return len(self.formulae)

    def simplicity_ratio(self) -> float:
        """Fraction of formulae that are unique. Near 1.0 indicates a mature,
        economical system (TE p. 19: 45 formulae for Achilles, 0 equivalent pairs)."""
        if not self.formulae:
            return 0.0
        return self.unique_count() / len(self.formulae)

# TE p. 19: Achilles has 45 different formulae across all five grammatical cases,
# none of the same metrical value as any other — perfect economy (simplicity = 1.0).
# Odysseus has 46 different formulae, only 2 equivalent pairs — near-perfect economy.

# ── Epithet Semantics: Ornamental vs. Particularized ─────────────────────────

# TE §5, pp. 21-22: The crucial semantic distinction Parry draws.

class EpithetKind:
    ORNAMENTAL    = "ornamental"    # fixed epithet; meaning not relevant to immediate context
    PARTICULARIZED = "particularized"  # epithet chosen for its specific meaning in this passage

# TE p. 21-22: The ornamental epithet has "no relation to the ideas expressed by
# the words of either the sentence or the whole passage in which it occurs."
# Its selection is governed entirely by metrical convenience, not contextual meaning.
# This frees the bard from finding a contextually apt word at every utterance —
# the formulary slot is filled automatically.

@dataclass
class Epithet:
    text: str
    kind: str           # EpithetKind.ORNAMENTAL or EpithetKind.PARTICULARIZED
    noun: str           # the noun it qualifies
    metrical_value: str
    meaning: str        # the signification, which may be partially lost (see HG)
    is_gloss: bool = False  # True if the word lacks a living correspondent (HG)

# ── The Homeric Gloss (HG) ────────────────────────────────────────────────────

# HG pp. 240-250: A *gloss* is "an element of vocabulary which has either no
# correspondence, or at best a remote one, with any element of vocabulary in the
# current language of an author's public." (HG p. 241)
# Parry's thesis: ornamental epithets that are glosses survived because they were
# metrically indispensable; the bard did not need to know their exact meaning.
# The auditor passes rapidly over them, feeling "an element which ennobles the
# heroic style." (HG p. 250)

@dataclass
class HomericGloss:
    """A word whose original signification was unknown or marginal even to Homer,
    yet retained for its metrical value and its quality of ξενική λέξις (HG)."""
    word: str
    attestation_count: int              # number of times used in Iliad + Odyssey
    always_ornamental: bool             # True when the word occurs only as epithet
    probable_felt_meaning: str          # the association Homer likely used (HG p. 248-249)
    metrical_indispensability: str      # why it could not be replaced (HG p. 247)

# ── Hexameter Slot Model ──────────────────────────────────────────────────────

# FM and TE: The dactylic hexameter is divided by fixed caesurae into slots.
# Formulae are classified by which slot(s) they fill.

class HexameterPosition(NamedTuple):
    name: str       # e.g. "penthemimeral-to-end", "bucolic-to-end", "line-filling"
    foot_start: int # 1-indexed foot where the formula begins
    foot_end: int   # 1-indexed foot where it ends (6 = verse end)
    short_form: str # conventional label used by Parry (e.g. "fem.caes.-end")

PENTHEMIMERAL_TO_END  = HexameterPosition("penthemimeral-to-end",  3, 6, "penth-end")
FEMININE_CAES_TO_END  = HexameterPosition("feminine-caesura-to-end", 3, 6, "fem-end")
BUCOLIC_TO_END        = HexameterPosition("bucolic-to-end",          4, 6, "buc-end")
LINE_INITIAL_TO_PENTH = HexameterPosition("line-initial-to-penthemimeral", 1, 3, "init-penth")
WHOLE_LINE            = HexameterPosition("line-filling",             1, 6, "whole")

# TE p. 9-10: The predicate hemistich τὸν δ᾽ ἠμείβετ᾽ ἔπειτα fills the
# line up to the feminine caesura; its 27 different subject completions each
# fill the space between the feminine caesura and the verse end. The result is
# an enormous combinatorial resource: any predicate hemistich mates with any
# grammatically compatible subject hemistich.

@dataclass
class HemistichPair:
    """TE pp. 10-13: Two interlocking formula systems — one for the predicate
    half, one for the subject half — that combine to produce metrically correct
    complete lines. This is the basic mechanism of oral composition."""
    predicate_formula: Formula   # fills line-start to feminine caesura
    subject_formulae: list[NounEpithetFormula] = field(default_factory=list)
    # subject_formulae: each fills feminine caesura to verse end with same metrical value

    def combinatorial_lines(self) -> int:
        """Upper bound on distinct lines producible from this hemistich pair."""
        return len(self.subject_formulae)

# ── Metrical Convenience as the Governing Principle ──────────────────────────

# TE p. 6, pp. 21-22; FM passim: Parry's central claim —
# the choice of words in formulary diction is determined not by meaning but by
# the need to fill a given metrical position. Two corollaries:
#   (a) Archaic / dialectal / Aeolic forms survive because they have unique
#       metrical values unavailable in Ionic (TE p. 6-7).
#   (b) The fixed epithet is ornamental because the poet has no "choice" of
#       epithet — there is typically only one formula per slot.

def metrical_value_matches(form_a: str, form_b: str) -> bool:
    """Stub: returns True if two metrical patterns are substitutable in context.
    In the real system (FM), Aeolic -οιο (–∪∪) and Ionic -ου (–) are NOT
    equivalent, so -οιο survives for positions requiring the longer value."""
    return form_a == form_b

# ── The Formula Type and Analogy ─────────────────────────────────────────────

# TE p. 14; HS pp. 272-276: A *formula type* is a pattern of grammatical
# structure and metrical shape that generates new formulae by analogy.
# Analogy is the creative mechanism: a bard hears and internalises the pattern
# and applies it to new noun-epithet combinations, extending the system without
# conscious novelty. (Introduction p. xxxii-xxxiii)

@dataclass
class FormulaType:
    """A structural template that generates individual formulae by analogy (HS §...).
    E.g. the type [noun–∪–] + [participle–∪∪–∪–] generates many distinct formulae
    following the same grammatical and metrical shape."""
    structural_pattern: str          # e.g. "pronoun + conjunction + participle + verb"
    metrical_pattern: str            # e.g. "–∪∪–∪∪–∪∪–∪–"
    attested_instances: list[str] = field(default_factory=list)  # specific formulae

    def productivity(self) -> int:
        """Number of distinct formulae the type has generated. High productivity
        signals a well-established traditional pattern (HS p. 321)."""
        return len(self.attested_instances)

# ── Diction vs. Language Distinction ─────────────────────────────────────────

# TE p. 6: Parry distinguishes two levels of analysis.
#   Language: all phonological, morphological, and lexical features of a dialect
#             at a given place and time.
#   Diction:  those same features as means by which a poet expresses thought —
#             the selection problem. Formulary diction is a subset of language.

class HomericAnalysisLevel:
    LANGUAGE = "language"   # synchronic-diachronic dialect study (Fick, Witte, Meister)
    DICTION  = "diction"    # which words/forms the poet *chose* and why (Parry's focus)

# ── Proof of Traditionality ───────────────────────────────────────────────────

# TE pp. 6-8, pp. 16-19: The argument structure for traditional character.
# The language proof (Ionic/Aeolic equivalents of identical metrical value show
# the system is pre-individual) is an analogue to the diction proof.

class TraditionalityProof(NamedTuple):
    """TE §2-4: Two parallel proofs that a feature is traditional, not personal.
    Both rest on the system property: no individual could have created a system
    of such extension and simplicity."""
    feature: str           # "Homeric language" or "noun-epithet formulae"
    extension_evidence: str  # breadth — how many cases/slots are covered
    simplicity_evidence: str # economy — near-absence of equivalent/superfluous elements
    # Conclusion: the system presupposes many generations of bards (TE p. 18)

language_proof = TraditionalityProof(
    feature="Homeric epic language",
    extension_evidence="Ionic and Aeolic/archaic forms cover all metrical values; "
                       "no significant metrical slot left unfilled",
    simplicity_evidence="Dialectal equivalents of equal metrical value are absent; "
                        "each slot has exactly one standard form (TE p. 7)",
)

diction_proof = TraditionalityProof(
    feature="Noun-epithet formulae for persons",
    extension_evidence="37 principal characters each have formulae for all "
                       "grammatical cases; 40 formulae cover same metrical length (TE p. 19)",
    simplicity_evidence="45 Achilles formulae across all cases: 0 pairs of equal "
                        "metrical value; 46 Odysseus formulae: only 2 equivalent pairs",
)

# ── Enjambement as Diagnostic of Oral Style (DE) ─────────────────────────────

# DE (1929), pp. 251-265: Parry classifies how Homeric sentences span line ends,
# using this distribution to prove that the hexameter end is a genuine unit boundary
# in oral (formulary) poetry but not in literary epic.

class EnjambementKind:
    NONE       = "none"       # verse end = sentence end (sharp break)
    UNPERIODIC = "unperiodic" # sentence ends at verse end but idea continues freely
    NECESSARY  = "necessary"  # sentence is incomplete at verse end (run-on required)

@dataclass
class EnjambementStats:
    """DE p. 254, table: proportion of verse-end types across six 100-line samples."""
    poem: str
    none_pct: float        # column I: verse = sentence
    unperiodic_pct: float  # column II: free addition continues past verse end
    necessary_pct: float   # column III: sentence forced across verse end

# DE p. 254 table (averages):
iliad_enjambement    = EnjambementStats("Iliad",         48.5, 24.8, 26.6)
odyssey_enjambement  = EnjambementStats("Odyssey",       44.8, 26.6, 28.5)
argonautica_enjamb   = EnjambementStats("Argonautica",   34.8, 16.0, 49.1)
aeneid_enjambement   = EnjambementStats("Aeneid",        38.3, 12.5, 49.2)

# DE conclusion: Homer has ~twice as many unperiodic enjambements and far fewer
# necessary enjambements than Apollonius or Virgil. The formulary diction, by
# filling complete hemistich or line slots, naturally produces complete thought
# units at verse end. Literary poets, freely choosing words, let sentences run
# across lines more often.

# ── Whole-Line Formulae and Cross-Tradition Evidence (WF) ────────────────────

# WF (1933), pp. 376-390: Parry shows that whole-line formulae — lines repeated
# verbatim — are common in Homer and have close parallels in South Slavic heroic
# song (Serbocroatian), confirming that formulary composition is a property of
# oral poetry generally, not a Greek peculiarity.

@dataclass
class WholeLineFormula:
    """WF: A complete hexameter (or decasyllable in South Slavic) that recurs
    verbatim to serve a repeated narrative function (introducing speeches,
    marking passage of time, describing arrivals)."""
    text: str
    language: str           # "Greek" or "Serbocroatian"
    narrative_function: str # e.g. "introduces speech", "marks dawn", "announces arrival"
    recurrence_count: int   # attestations within the tradition

# WF p. 377: Parry divides literature into oral and written at the highest level.
# Homer belongs to the oral category, which is "primitive, popular, natural, and heroic."

class PoetryKind:
    ORAL    = "oral"    # improvised from formulary stock; no verbatim memorisation
    WRITTEN = "written" # individual poet chooses words freely; metre does not force formula

# ── Theme: The Larger Compositional Unit ─────────────────────────────────────

# Introduction pp. xli-xliii; CH (Ćor Huso notes): Late in Parry's work,
# the *theme* emerges as a unit above the formula — a recurrent scene type
# (arming, feasting, assembly, departure) that the poet deploys in a
# traditional manner.

@dataclass
class Theme:
    """A recurrent element of narration in oral poetry; a unit of composition
    larger than the formula but likewise traditional (Introduction p. xli)."""
    name: str                # e.g. "arming scene", "feast scene", "singer's rest"
    kind: str                # "essential", "ornamental", or "major/minor/simple" (CH p. 446)
    typical_line_count: int  # approximate length; varies by singer and occasion
    iliad_occurrences: int   # number of attestations
    odyssey_occurrences: int

# Theme classification (Introduction p. xlii): major, minor, simple, essential,
# decorative — categories Parry sketched but never fully defined before his death.

# ── Traditional Metaphor (TM) ────────────────────────────────────────────────

# TM (1933), pp. 365-375: Fixed metaphorical phrases are also governed by
# metrical convenience and tradition. The traditional metaphor "found its place
# in the even level of this perfect narrative style, where no phrase stood out
# by itself to seize the attention of the hearers" (TM p. 373).
# The fixed metaphor is "an incantation of the heroic" — its meaning is its
# embeddedness in the tradition, not its literal content.

@dataclass
class TraditionalMetaphor:
    text: str
    literal_meaning: str         # what it says
    traditional_function: str    # why the tradition kept it (TM p. 373-374)
    metrical_value: str

# ── Singer Competence Model ───────────────────────────────────────────────────

# HS (1930) pp. 266-324; Introduction p. xxiv, xxxiv: Parry's account of the
# oral singer. The bard does not memorise verbatim; he improvises from his
# repertoire of formulae and themes. Fluency requires that formula selection be
# automatic — below the level of deliberate word-choice.

@dataclass
class Singer:
    """A model of an oral bard as a formulary improviser (HS, HL, CH)."""
    tradition: str              # "Greek heroic", "Serbocroatian heroic"
    active_formulae: int        # rough count of memorised formula tokens
    active_themes: int          # rough count of internalised theme patterns
    literate: bool = False      # oral tradition = illiterate; literacy changes the style

    def composition_mode(self) -> str:
        if self.literate:
            return "written individual"   # PoetryKind.WRITTEN
        return "oral improvisation"       # PoetryKind.ORAL — formulae chosen automatically

# HS p. 272: "The formula and the formula type are part of the technique which
# Homer used to express his ideas in his poems." The singer's mastery is of
# technique, not of text — he carries patterns, not lines.

# ── Economy Principle (Thrift) ────────────────────────────────────────────────

# Introduction p. xxvii; TE pp. 16-19: Economy (or *thrift*) is the defining
# property that distinguishes a traditional system from a personal one.
# A single poet could produce at most an insignificant number of noun-epithet
# formulae; if he produced even two or three, equivalent pairs would appear.
# The near-total absence of equivalents in Homer proves no single mind created it.

def economy_violated(system: FormulaSystem, threshold: float = 0.10) -> bool:
    """Returns True if the system's equivalent-formula rate exceeds threshold,
    suggesting non-traditional or literary origin (TE p. 18).
    Homer's systems are typically < 15% equivalent."""
    if not system.formulae:
        return False
    return (system.equivalent_count() / len(system.formulae)) > threshold

# Apollonius and Virgil comparison (TE p. 18, FM): literary poets produce
# many equivalent noun-epithet formulae because they choose words by meaning,
# not by metrical slot — economy is absent, confirming non-traditional origin.

# ── Cross-Traditional Validation ─────────────────────────────────────────────

# HL (1932), pp. 325-364; WF (1933): Parry validates the Homeric analysis by
# observing living South Slavic oral poetry. The same formulary mechanism
# operates: whole-line formulae, systematic noun-epithet pairs, theme-based
# improvisation. Differences (less strict economy, greater variation between
# singers) reflect a tradition less fully worked-out than Homer's.

@dataclass
class TraditionComparison:
    """WF / HL: Structural comparison of two oral traditions."""
    tradition_a: str
    tradition_b: str
    shared_mechanisms: list[str]   # properties found in both
    differences: list[str]         # properties that distinguish them

greek_slavic = TraditionComparison(
    tradition_a="Greek Homeric heroic",
    tradition_b="South Slavic (Serbocroatian) heroic",
    shared_mechanisms=[
        "whole-line formulae for recurrent narrative functions",
        "noun-epithet formulae filling fixed metrical slots",
        "theme-based improvisation (arming, feast, departure)",
        "oral composition without verbatim memorisation",
    ],
    differences=[
        "Greek system shows stricter economy (fewer equivalent formulae)",
        "Serbocroatian variation between singers is greater",
        "Hexameter is metrically more rigid than decasyllable (DE p. 445 note)",
        "Enjambement patterns differ in degree but not in kind",
    ],
)

# ── Historical Method in Literary Criticism (HC) ─────────────────────────────

# HC (1936), pp. 408-413: Parry argues that understanding the Iliad and Odyssey
# requires reconstructing the conditions — specifically the absence of writing —
# under which they were made. The "historical method" means reading poetry as
# an expression of its age's way of life, not as a text to be judged by
# modern or classical literary standards.

@dataclass
class HistoricalMethodApplication:
    """HC: The principle that a work of art can be fully understood only by
    recovering the shared world of author and audience."""
    text: str
    recovery_obstacle: str         # what modern readers lack that Homer's audience had
    formulary_implication: str     # how formulary analysis addresses the obstacle

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_formula_definition() -> None:
    # Illustrates TE §3: constructing a formula object and checking essential idea.
    dawn_formula = Formula(
        text="ἠμὸς δ᾽ ἠριγένεια φάνη ῥοδοδάκτυλος Ἠώς",
        essential_idea="when day broke",       # TE p. 13: all stylistic surplus stripped
        metrical_value="–∪∪–∪∪–∪∪–∪∪–∪–",
        position="whole_line",
        use_count=20,
    )
    assert dawn_formula.essential_idea == "when day broke"

def test_example_economy_of_achilles() -> None:
    # Illustrates TE p. 19: Achilles system has 0 equivalent pairs — perfect economy.
    achilles_nom = NounEpithetFormula(
        noun="Achilleus", epithet="podarkēs dios",
        grammatical_case="nominative", metrical_value="∪–∪–∪∪–∪–∪",
        formula_type=FormulaKind.UNIQUE, use_count=3,
    )
    system = FormulaSystem(referent="Achilles", formulae=[achilles_nom])
    assert system.simplicity_ratio() == 1.0
    assert not economy_violated(system)

def test_example_hemistich_pairing() -> None:
    # Illustrates TE pp. 10-13: predicate + subject hemistichs combine freely.
    predicate = Formula(
        text="τὸν δ᾽ ἠμείβετ᾽ ἔπειτα",
        essential_idea="X answered",
        metrical_value="–∪–∪–∪",    # fills line to feminine caesura
        position="line-initial-to-fem-caesura",
        use_count=251,
    )
    subjects = [
        NounEpithetFormula("Odysseus", "polūtlas dios", "nominative",
                           "∪–∪–∪∪–∪–∪", FormulaKind.UNIQUE, 38),
        NounEpithetFormula("Achilleus", "podarkēs dios", "nominative",
                           "∪–∪–∪∪–∪–∪", FormulaKind.UNIQUE, 3),
    ]
    pair = HemistichPair(predicate_formula=predicate, subject_formulae=subjects)
    assert pair.combinatorial_lines() == 2  # 2 subjects × 1 predicate = 2 lines

def test_example_enjambement_contrast() -> None:
    # Illustrates DE p. 254: Homer has far fewer necessary enjambements than Virgil.
    ratio_homer  = iliad_enjambement.necessary_pct / iliad_enjambement.unperiodic_pct
    ratio_virgil = aeneid_enjambement.necessary_pct / aeneid_enjambement.unperiodic_pct
    assert ratio_homer < ratio_virgil   # formulary diction resists mid-sentence line-breaks

def test_example_gloss_survival() -> None:
    # Illustrates HG: a gloss survives because it is metrically indispensable,
    # not because its meaning is understood.
    eurōpa_gloss = HomericGloss(
        word="εὐρύοπα",          # broad-seeing / wide-voiced epithet of Zeus
        attestation_count=14,
        always_ornamental=True,
        probable_felt_meaning="wide-ruling or wide-voiced Zeus — vague association",
        metrical_indispensability="Fills bucolic-diaeresis to verse-end; no Ionic "
                                   "equivalent of equal metrical value exists (HG p. 247)",
    )
    assert eurōpa_gloss.always_ornamental

def test_example_formula_type_analogy() -> None:
    # Illustrates HS: analogy generates new formulae from an existing type.
    speech_type = FormulaType(
        structural_pattern="pronoun + conjunction + participle + verb (προσέφη)",
        metrical_pattern="–∪∪–∪∪–∪–",
        attested_instances=[
            "τὸν δ᾽ ἐπιμασσάμενος προσέφη",   # ι 446
            "τὸν δὲ χολωσαμένη προσέφη",        # ω 516
            "τὴν δ᾽ ἐπιθαρύνων προσέφη",        # Δ 183
        ],
    )
    assert speech_type.productivity() == 3

def test_example_tradition_comparison() -> None:
    # Illustrates WF / HL: Greek and South Slavic share formulary mechanisms.
    assert "whole-line formulae for recurrent narrative functions" \
        in greek_slavic.shared_mechanisms
    assert len(greek_slavic.differences) > 0

def test_example_singer_model() -> None:
    # Illustrates HS: oral singer composes automatically from formula stock.
    avdo = Singer(
        tradition="South Slavic heroic",
        active_formulae=5000,   # approximate; Parry collection data (Introduction p. xxxviii)
        active_themes=200,
        literate=False,
    )
    assert avdo.composition_mode() == "oral improvisation"

def test_example_traditionality_proof() -> None:
    # Illustrates TE §4: the two-property proof structure.
    assert diction_proof.feature == "Noun-epithet formulae for persons"
    # A system of 45 formulae for one character with 0 equivalent pairs
    # cannot be the work of one person (TE p. 18).
    achilles_system = FormulaSystem(
        referent="Achilles",
        formulae=[
            NounEpithetFormula("Achilleus", epithet, case, mv,
                               FormulaKind.UNIQUE, 0)
            for epithet, case, mv in [
                ("podarkēs dios", "nominative", "A"),
                ("pēlēïadēo", "genitive", "B"),
                ("pēlēïonos", "genitive", "C"),
            ]
        ],
    )
    assert not economy_violated(achilles_system)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: FM (Homeric Formulae and Homeric Metre) metrical analysis — requires
#   detailed knowledge of dactylic prosody rules; the core conclusions are captured
#   in the metrical_value fields and the HexameterPosition model.
# uncovered: TD (Traces of the Digamma in Ionic and Lesbian Greek) — narrowly
#   linguistic; concerns a specific consonant's metrical effects, not the oral
#   theory.
# uncovered: quantitative statistical counting method — Parry's actual counts of
#   all 28,000+ lines of the Iliad and Odyssey are data, not algorithm; modelling
#   them would require the full Greek text corpus.
# uncovered: aesthetic critique of the oral tradition — Parry's claims about the
#   beauty and "nobility" of traditional diction (TM, WW) are qualitative judgements
#   not amenable to data-structure modelling.
# uncovered: HL dialectological argument — the artificial creation of the hexametric
#   language from Aeolic and Ionic elements; captured in language_proof but not
#   worked out in phonological detail.
# uncovered: field-work methodology (CH / HPH) — recording practices, interviewing
#   technique, phonograph discs; outside the scope of formulary theory proper.
