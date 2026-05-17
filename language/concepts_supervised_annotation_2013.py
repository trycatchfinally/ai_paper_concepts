"""
Dukes, Atwell & Habash (2013) — "Supervised Collaboration for Syntactic Annotation of Quranic Arabic"
Language Resources and Evaluation 47(1): 33–62.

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

# ── Arabic morphology: part-of-speech tagset ──────────────────────────────────
# §3.3, Figure 6 — the full tagset for morphological segments (prefixes, stems, suffixes).
# Quranic Arabic has a much richer particle inventory than Modern Standard Arabic.

class POS(Enum):
    # Nominals
    N    = auto()   # noun (اسم)
    PN   = auto()   # proper noun (اسم علم)
    IMPN = auto()   # imperative verbal noun (اسم فعل أمر)
    PRON = auto()   # personal pronoun (ضمير)
    DEM  = auto()   # demonstrative pronoun (اسم إشارة)
    REL  = auto()   # relative pronoun (اسم موصول)
    ADJ  = auto()   # adjective (صفة)
    NUM  = auto()   # number (رقم)
    # Adverbs
    T    = auto()   # time adverb (ظرف زمان)
    LOC  = auto()   # location adverb (ظرف مكان)
    # Verb
    V    = auto()   # verb (فعل)
    # Preposition
    P    = auto()   # preposition (حرف جر)
    # lām prefixes — paper distinguishes three semantically distinct lāms
    EMPH = auto()   # emphatic lām prefix (لام التوكيد)
    IMPV = auto()   # imperative lām prefix (لام الأمر)
    PRP  = auto()   # purpose lām prefix (لام التعليل)
    # Conjunctions
    CONJ = auto()   # coordinating conjunction (حرف عطف)
    SUB  = auto()   # subordinating conjunction (حرف مصدري)
    # Particles — Quranic Arabic has ~25 distinct functional particles
    ACC  = auto()   # accusative particle (حرف نصب)
    AMD  = auto()   # amendment particle (حرف استدراك)
    ANS  = auto()   # answer particle (حرف جواب)
    AVR  = auto()   # aversion particle (حرف ردع)
    CAUS = auto()   # particle of cause (حرف سببية)
    CERT = auto()   # particle of certainty (حرف تحقيق)
    COND = auto()   # conditional particle (حرف شرط)
    EQ   = auto()   # equalization particle (حرف تسوية)
    EXH  = auto()   # exhortation particle (حرف تحضيض)
    EXL  = auto()   # explanation particle (حرف تفصيل)
    EXP  = auto()   # exceptive particle (أداة استثناء)
    FUT  = auto()   # future particle (حرف استقبال)
    INC  = auto()   # inceptive particle (حرف ابتداء)
    INTG = auto()   # interrogative particle (حرف استفهام)
    NEG  = auto()   # negative particle (حرف نفي)
    PREV = auto()   # preventive particle (حرف كاف)
    PRO  = auto()   # prohibition particle (حرف نهي)
    REM  = auto()   # resumption particle (حرف استئنافية)
    RES  = auto()   # restriction particle (أداة حصر)
    RET  = auto()   # retraction particle (حرف إضراب)
    SUP  = auto()   # supplemental particle (حرف زائد)
    SUR  = auto()   # surprise particle (حرف فجاءة)
    VOC  = auto()   # vocative particle (حرف نداء)
    INL  = auto()   # Quranic initials — the disconnected letters (حروف مقطعة)


# ── Morphological features ────────────────────────────────────────────────────
# §3.3, Figure 5 — feature-value matrix produced by the offline rule-based tagger.
# These are the axes of the matrix; each morphological segment gets one value per axis.

class Person(Enum):
    FIRST  = "1"
    SECOND = "2"
    THIRD  = "3"

class Gender(Enum):
    MASCULINE = "M"
    FEMININE  = "F"

class Number(Enum):
    SINGULAR = "S"
    DUAL     = "D"
    PLURAL   = "P"

class Aspect(Enum):
    PERFECT   = "PERF"   # paper: فعل ماض (past / perfect verb)
    IMPERFECT = "IMPF"   # paper: فعل مضارع (present / imperfect verb)

class Voice(Enum):
    ACTIVE  = "ACT"
    PASSIVE = "PASS"

class GrammaticalCase(Enum):
    NOMINATIVE  = "NOM"   # مرفوع — subjects of verbs; influenced by nominative government
    ACCUSATIVE  = "ACC"   # منصوب — objects; circumstantial accusative (حال), cognate accusative
    GENITIVE    = "GEN"   # مجرور — objects of prepositions; the genitive construction (مضاف إليه)

class VerbMood(Enum):
    INDICATIVE  = "IND"   # مرفوع — default imperfect mood
    SUBJUNCTIVE = "SUBJ"  # منصوب — introduced by accusative particles
    JUSSIVE     = "JUSS"  # مجزوم — introduced by conditional or prohibitive particles


# ── Morphological segment ─────────────────────────────────────────────────────
# The atom of annotation. A single whitespace-delimited Quranic word-form (كلمة)
# decomposes into 1–N segments. §3.3 notes that 54% of the Quran's 77,430 words
# require segmentation, producing 127,806 segments total.

@dataclass
class MorphSegment:
    pos:    POS
    # Feature fields below are None when not applicable to the segment's POS.
    root:   Optional[str]   = None   # e.g. "jEl" for جعل; 3-or-4-letter Arabic root
    lemma:  Optional[str]   = None   # canonical dictionary entry form
    stem:   Optional[str]   = None   # surface stem after clitic removal
    person: Optional[Person] = None
    gender: Optional[Gender] = None
    number: Optional[Number] = None
    aspect: Optional[Aspect] = None
    voice:  Optional[Voice]  = None
    form:   Optional[int]    = None  # Arabic verb form (I–X); paper uses Roman numerals
    case:   Optional[GrammaticalCase] = None
    mood:   Optional[VerbMood]        = None


@dataclass
class QuranicWord:
    """One whitespace-delimited Arabic word-form (كلمة) in the Quranic text."""
    chapter:  int              # سورة — surah number (1–114)
    verse:    int              # آية — ayah number
    position: int              # word position within the verse
    form:     str              # the raw Arabic script as it appears in the text
    segments: list[MorphSegment] = field(default_factory=list)

    @property
    def reference(self) -> str:
        """Human-readable reference in the form used by the paper: (chapter:verse:position)."""
        return f"({self.chapter}:{self.verse}:{self.position})"


# ── Machine-readable tag encoding ────────────────────────────────────────────
# §3.3, Figure 5 — the compact tag string stored in the linguistic database.
# e.g. "f:CONJ+ POS:V ROOT:jEl 1MP PERF ACT (I) PRON:3MP"
# This encoding is consumed by the rule-based tools but not shown to collaborators.

def parse_tag_string(tag: str) -> list[MorphSegment]:
    """Stub: convert the compact database tag format to a list of MorphSegment objects.
    Parsing is a mechanical tokenization task; the structure above is what matters here.
    """
    return []


# ── Natural language generation for annotation display ───────────────────────
# §3.3 — template-based NLG converts the machine-readable tags into readable
# grammatical descriptions shown in English and Arabic on the website (Figure 4).
# This translation from tags to prose is central to attracting non-technical volunteers.

def generate_grammatical_description(word: QuranicWord, language: str = "en") -> str:
    """Stub: template-based NLG producing a textual summary of a word's annotation.
    The paper's example for fafataqnāhumā (21:30:4) reads:
      'A resumption particle, verb, subject pronoun and object pronoun.'
    followed by per-segment explanations in both English and Arabic.
    """
    return ""


# ── Collaboration roles ───────────────────────────────────────────────────────
# §4.1 — the three-tier role hierarchy is the key architectural decision that
# distinguishes supervised collaboration from pure crowdsourcing (AMT majority-vote).

class Role(Enum):
    CONTRIBUTOR = "contributor"  # read-only access; can post suggested corrections
    EDITOR      = "editor"       # read + write to linguistic database; reviews suggestions
    SUPERVISOR  = "supervisor"   # read-only + veto power over incorrect suggestions


@dataclass
class Annotator:
    pseudonym: str
    role:      Role
    # Supervisors are promoted contributors with consistent high accuracy
    # and suitable academic credentials (§4.1).


# ── Annotation suggestion and veto workflow ───────────────────────────────────
# §4.1 — the message-board workflow. Suggestions are not applied directly;
# editors compare them to gold-standard reference works before updating the database.

class SuggestionStatus(Enum):
    OPEN     = "open"     # awaiting review
    VETOED   = "vetoed"   # rejected by a supervisor before reaching an editor
    ACCEPTED = "accepted" # applied to the linguistic database by an editor
    REJECTED = "rejected" # reviewed by an editor but found incorrect


@dataclass
class Suggestion:
    """A proposed correction posted to the message board for a specific word."""
    word:      QuranicWord
    author:    Annotator
    text:      str              # free-text discussion entry (not restricted multiple-choice)
    status:    SuggestionStatus = SuggestionStatus.OPEN
    vetoed_by: Optional[Annotator] = None   # set when a supervisor vetoes


# ── Multi-stage annotation pipeline ──────────────────────────────────────────
# §4.1, Figure 12 — five stages measured against gold-standard random samples.
# Accuracy figures come from three non-overlapping 1,000-word random samples.

@dataclass
class AnnotationStage:
    name:     str
    accuracy: float   # fraction of words where ALL features match gold standard

# The five stages in the paper (§5.1, Figure 12):
PIPELINE_STAGES: list[AnnotationStage] = [
    AnnotationStage("Automatic rule-based annotation",             0.772),
    AnnotationStage("Initial offline correction by 2 experts",     0.896),
    AnnotationStage("Online proofreading without supervisors",      0.925),  # 3 months
    AnnotationStage("Online proofreading with supervisors",         0.969),  # 6 months
    AnnotationStage("Online proofreading with supervisors (cont.)", 0.987),  # 12 months
]


# ── Inter-annotator disagreement resolution procedure ────────────────────────
# §4.2 — the escalating resolution ladder applied when annotators disagree.
# The paper argues this produces better results than majority-vote crowdsourcing
# for a sensitive, deeply annotated corpus.

class ResolutionMethod(Enum):
    GUIDELINES  = "consult_annotation_guidelines"
    CITE_REFS   = "cite_competing_references"
    GOLD_STD    = "defer_to_gold_standard"     # Salih (2007), Lane (1992), Wright (2007)
    UNRESOLVED  = "unresolved"                 # rare; translation debates may not converge


@dataclass
class DisagreementThread:
    """A message-board thread that records an inter-annotator disagreement."""
    word:       QuranicWord
    messages:   list[tuple[Annotator, str]]   # (author, message_text)
    resolution: Optional[ResolutionMethod] = None
    outcome:    Optional[str]              = None   # e.g. "changed to masculine"


# ── Gold-standard reference works ────────────────────────────────────────────
# §3.2 — the authoritative references used to cross-check corpus annotations.
# These serve as a substitute for inter-annotator agreement statistics (κ),
# which are hard to apply directly to free-text grammatical analysis.

@dataclass
class GoldStandardReference:
    short_name: str
    full_title:  str
    coverage:    str   # what aspects of annotation it verifies

GOLD_STANDARDS: list[GoldStandardReference] = [
    GoldStandardReference(
        short_name = "Salih (2007)",
        full_title  = "al-i'rāb al-mufassal li-kitāb allāh al-murattal",
        coverage    = "Syntactic i'rāb analysis for all 77,430 Quranic words; 12 vols / 10,000 pp",
    ),
    GoldStandardReference(
        short_name = "Lane (1992)",
        full_title  = "Arabic-English Lexicon",
        coverage    = "Root/lemma, verb forms, grammatical gender for classical Arabic",
    ),
    GoldStandardReference(
        short_name = "Wright (2007)",
        full_title  = "A Grammar of the Arabic Language",
        coverage    = "Derived verb forms (I–X) and morphological structure",
    ),
]


# ── Dependency grammar representation (i'rāb) ────────────────────────────────
# §3.2, §3.3 — the paper encodes traditional Arabic grammar (i'rāb, إعراب) as
# a dependency treebank rather than reusing phrase-structure or Penn-style brackets.
# The claim (§3.2) is that traditional Arabic grammar is a historic origin of
# modern dependency grammar (Kruijff 2006; Owens 1988).

@dataclass
class DependencyRelation:
    head:     MorphSegment          # governor in the dependency
    dependent: MorphSegment         # governed element
    relation:  str                  # label drawn from i'rāb terminology, e.g. "فاعل", "مفعول به"


@dataclass
class DependencyGraph:
    """A syntax graph for a single Quranic verse (āyah, آية)."""
    chapter: int
    verse:   int
    nodes:   list[MorphSegment]
    edges:   list[DependencyRelation]
    # The graph includes hidden non-terminal phrase nodes, unlike flat dependency lists.
    # This visualization approach is novel for Arabic (§3.3, Figure 7) and was
    # subsequently adapted for Amharic (Gasser, 2010).


# ── Arabic lexical hierarchy: root → lemma → stem ────────────────────────────
# §2 — root, lemma, and stem are distinct concepts in Arabic morphology.
# Conflating them is a common error in NLP tooling for Arabic.

@dataclass
class ArabicLexicalUnit:
    root:  str   # abstract 3-or-4-letter sequence (not a real word); groups related words
    lemma: str   # canonical non-inflected representative word used as dictionary headword
    stem:  str   # surface form after clitic removal; may not be a standalone word


# ── Accuracy metric ───────────────────────────────────────────────────────────
# §5.1 — strict word-level accuracy: all features must be correct.
# Partial credit (e.g. right POS, wrong case) counts as a failure.

def word_accuracy(sample: list[tuple[QuranicWord, QuranicWord]]) -> float:
    """Compute the fraction of words where all annotated features match the gold standard.

    Each pair is (corpus_annotation, gold_standard_annotation).
    'All features' means: segmentation, POS, gender, person, number, case, mood, form.
    """
    if not sample:
        return 0.0
    correct = sum(1 for corpus, gold in sample if corpus == gold)
    return correct / len(sample)


# ── AMT crowdsourcing comparison ─────────────────────────────────────────────
# §5.2 — an Amazon Mechanical Turk (AMT) experiment was run on 500 words of POS
# tagging only (not full morphological features) to compare supervised collaboration
# against majority-vote crowdsourcing. Six workers reviewed independently with a
# screening test to filter non-Arabic-speakers.

@dataclass
class AMTExperiment:
    sample_size:        int    = 500
    initial_accuracy:   float  = 0.896  # stage 2 data used as input (Figure 12)
    final_accuracy:     float  = 0.912  # after AMT review; +1.6 pp improvement
    reviewers_per_word: int    = 6
    # Compare: unsupervised online collaboration reached 0.925 on the full feature set.
    # Supervised online collaboration reached 0.987 after 12 months.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_morph_segment_for_fafataqnahuma() -> None:
    # Illustrates the morphological segmentation of a single Quranic word-form.
    # §3.3 / Figure 4: fafataqnāhumā (ففتقناهما), verse (21:30), 4 segments.
    word = QuranicWord(chapter=21, verse=30, position=10, form="ففتقناهما")
    word.segments = [
        MorphSegment(pos=POS.CONJ),                                    # fa — resumption particle
        MorphSegment(pos=POS.V, root="ftq", person=Person.FIRST,
                     gender=Gender.MASCULINE, number=Number.PLURAL,
                     aspect=Aspect.PERFECT, voice=Voice.ACTIVE, form=1),  # fataqnā
        MorphSegment(pos=POS.PRON, person=Person.FIRST,
                     number=Number.PLURAL),                             # nā — subject pronoun
        MorphSegment(pos=POS.PRON, person=Person.THIRD,
                     number=Number.DUAL),                               # humā — object pronoun
    ]
    assert len(word.segments) == 4
    assert word.reference == "(21:30:10)"


def test_example_pipeline_accuracy_trend() -> None:
    # Verifies that each annotation stage improves on the previous one.
    accuracies = [s.accuracy for s in PIPELINE_STAGES]
    for i in range(1, len(accuracies)):
        assert accuracies[i] > accuracies[i - 1]
    # The supervisory role (introduced at stage 4) boosted suggestion quality by 22 pp:
    # 74% valid suggestions without supervisors → 96% with supervisors (§5.1).
    without_supervisors_valid_pct = 1331 / 1801
    with_supervisors_valid_pct    = 1271 / 1327
    assert (with_supervisors_valid_pct - without_supervisors_valid_pct) > 0.20


def test_example_grammatical_case_determines_irab_label() -> None:
    # §3.2 — in i'rāb, a noun's case encodes its syntactic function.
    # A noun in the nominative case is the subject (فاعل);
    # in the accusative, it is the object (مفعول به) or a circumstantial accusative (حال).
    # The circumstantial accusative must be accusative — a supervisor uses this rule
    # to veto an incorrect suggestion in §4.1 ("for a noun to be hal it must be mansoob").
    subject_noun = MorphSegment(pos=POS.N, case=GrammaticalCase.NOMINATIVE)
    object_noun  = MorphSegment(pos=POS.N, case=GrammaticalCase.ACCUSATIVE)
    # hal (circumstantial accusative) is only possible with accusative case:
    assert object_noun.case == GrammaticalCase.ACCUSATIVE
    assert subject_noun.case != GrammaticalCase.ACCUSATIVE


def test_example_role_hierarchy_veto_power() -> None:
    # §4.1 — supervisors can veto suggestions before editors see them.
    supervisor  = Annotator(pseudonym="RZ", role=Role.SUPERVISOR)
    contributor = Annotator(pseudonym="FS", role=Role.CONTRIBUTOR)
    word        = QuranicWord(chapter=5, verse=24, position=1, form="...")
    suggestion  = Suggestion(word=word, author=contributor, text="Could we add hal here?")
    # Supervisor vetoes because the noun is marfoo' (nominative), not mansoob (accusative).
    suggestion.status    = SuggestionStatus.VETOED
    suggestion.vetoed_by = supervisor
    assert suggestion.vetoed_by.role == Role.SUPERVISOR
    assert suggestion.status == SuggestionStatus.VETOED


def test_example_gold_standard_resolution() -> None:
    # §4.2 — when annotators disagree and cite conflicting references,
    # the gold standard (Salih 2007 / Lane 1992) is treated as definitive.
    resolution = DisagreementThread(
        word       = QuranicWord(chapter=13, verse=11, position=1, form="معقبات"),
        messages   = [],
        resolution = ResolutionMethod.GOLD_STD,
        outcome    = "Changed to masculine; Lane's Lexicon confirms grammatically masculine",
    )
    assert resolution.resolution == ResolutionMethod.GOLD_STD


def test_example_amt_comparison() -> None:
    # §5.2 — AMT workers (6 independent reviewers, POS-only, 500-word sample)
    # improved accuracy by 1.6 pp, versus 2.9 pp for unsupervised online collaboration
    # (both starting from the same 89.6% baseline).
    exp = AMTExperiment()
    improvement = exp.final_accuracy - exp.initial_accuracy
    assert abs(improvement - 0.016) < 1e-9   # 1.6 pp as reported


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: drill-down interface — a UI design pattern (Figure 2); no algorithmic content to model
# uncovered: contextual hyperlink generation ("See Also") — dynamically generated per POS/role; stub in generate_grammatical_description covers the NLG side
# uncovered: phonetic transcription — automatically generated; not a contribution of this paper
# uncovered: κ-statistic inter-annotator agreement — paper explicitly notes it cannot be applied here (§5.1); a code illustration would misrepresent the paper's position
# uncovered: morphological search / concordance tool — a search-index engineering task; not the paper's core contribution
# uncovered: quality labels (future work) — proposed but not implemented in the evaluated system (§6)
# uncovered: anaphora resolution (future work) — planned but not described in the paper (§6)
