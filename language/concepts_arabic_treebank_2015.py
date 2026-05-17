"""
Dukes (2015) — "Statistical Parsing by Machine Learning from a Classical Arabic Treebank"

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


# ── Orthographic representation (Ch. 4) ───────────────────────────────────────

class Script(Enum):
    UTHMANI    = "uthmani"   # original Quranic orthography; used in corpus annotation
    BUCKWALTER = "buckwalter"  # ASCII transliteration scheme for computational processing


@dataclass
class QuranicLocation:
    """Hierarchical address within the Quran — (sura, aya, word, token).

    The paper uses a dot-notation like 2:5:3:1 to identify sub-word tokens (§4.4.2).
    """
    sura:   int    # chapter number (1–114)
    aya:    int    # verse number
    word:   int    # word position within the verse
    token:  int    # sub-word token after morphological segmentation


@dataclass
class OrthographicToken:
    """A Unicode codepoint sequence in Uthmani script with Buckwalter transliteration."""
    uthmani:    str   # original Uthmani Arabic
    buckwalter: str   # extended Buckwalter transliteration (§4.4.5)
    location:   Optional[QuranicLocation] = None


# ── Morphological representation (Ch. 5) ──────────────────────────────────────

class PartOfSpeech(Enum):
    """Part-of-speech hierarchy derived from traditional Arabic grammar i'rāb (§5.4)."""
    NOUN              = "N"
    PROPER_NOUN       = "PN"
    PERSONAL_PRONOUN  = "PRON"
    DEMONSTRATIVE     = "DEM"
    RELATIVE          = "REL"
    ADJECTIVE         = "ADJ"
    ADVERB            = "ADV"
    VERB              = "V"
    PREPOSITION       = "P"
    CONJUNCTION       = "CONJ"
    PARTICLE          = "PART"
    QURANIC_INITIAL   = "INI"   # isolated letters at sura openings (§5.7.1)


@dataclass
class MorphologicalFeatures:
    """Feature-value pairs for a morphological segment (§5.3.2)."""
    gender:  Optional[str] = None   # masculine / feminine
    number:  Optional[str] = None   # singular / dual / plural
    person:  Optional[str] = None   # 1st / 2nd / 3rd (verbs)
    case:    Optional[str] = None   # nominative / accusative / genitive
    state:   Optional[str] = None   # definite / indefinite / construct


@dataclass
class MorphologicalSegment:
    """One morphological analysis of a token: POS + features + root/pattern (§5).

    Classical Arabic morphology is root-and-pattern: most words derive from a
    tri-consonantal root (e.g. k-t-b for writing) combined with a vowel pattern.
    """
    token:      OrthographicToken
    pos:        PartOfSpeech
    root:       str                    # tri-consonantal root (§5.2.2)
    pattern:    str                    # morphological pattern, e.g. CaCaCa for past-tense verb
    lemma:      str                    # citation form (§5.2.4)
    features:   MorphologicalFeatures = field(default_factory=MorphologicalFeatures)
    prefixes:   list[str] = field(default_factory=list)  # proclitics (§5.8.1)
    suffixes:   list[str] = field(default_factory=list)  # enclitics and inflectional suffixes (§5.8.2)


# ── Syntactic representation — hybrid dependency-constituency (Ch. 6) ──────────

class DependencyRelation(Enum):
    """Dependency labels from traditional i'rāb grammar (§6.2.2)."""
    SUBJECT    = "subj"    # fāʿil: the doer of a verbal action
    OBJECT     = "obj"     # mafʿūl bih: direct object
    PREDICATE  = "pred"    # khabar: predicate of a nominal sentence
    TOPIC      = "top"     # mubtadaʾ: topic/subject of a nominal sentence
    MODIFIER   = "mod"
    GENITIVE   = "gen"     # muḍāf ilayhi: genitive in iḍāfa (construct state)
    CONJ       = "conj"
    ROOT       = "root"


@dataclass
class DependencyArc:
    """A directed arc from head token to dependent token."""
    head:     int              # index of head token in sentence
    dependent: int             # index of dependent token
    relation:  DependencyRelation


@dataclass
class PhraseNode:
    """A constituent node in the phrase-structure (constituency) tree (§6.2.3)."""
    label:    str                         # e.g. "NP", "VP", "S"
    children: list["PhraseNode | int"] = field(default_factory=list)
    # children are either sub-phrases or terminal token indices


@dataclass
class HybridSyntacticRepresentation:
    """The paper's core representational contribution: a combined dependency +
    constituency structure for a single sentence (§6.3).

    Traditional Arabic i'rāb is inherently hybrid — it describes phrase boundaries
    (like constituency) and grammatical functions (like dependency) simultaneously.
    The thesis argues this hybrid form improves parsing F1 vs. pure dependency.
    """
    tokens:         list[OrthographicToken]
    dependency_arcs: list[DependencyArc] = field(default_factory=list)
    phrase_tree:     Optional[PhraseNode] = None


# ── Ellipsis and dropped pronouns (§6.2.4) ────────────────────────────────────

@dataclass
class EllipsisNode:
    """An implicit element reconstructed by taqdīr (mental supply by the grammarian).

    Classical Arabic frequently drops subject pronouns and other recoverable elements.
    The thesis provides the first statistical parser for ellipsis in any language.
    """
    position:     int     # insertion point in the token sequence
    reconstructed: str    # the reconstructed implicit form (taqdīr)
    category:     str     # grammatical category of the elided element


# ── Graph-transformation baseline (Ch. 9) ─────────────────────────────────────

def convert_hybrid_to_pure_dependency(
    hybrid: HybridSyntacticRepresentation,
) -> list[DependencyArc]:
    """Stub: apply graph transformations to collapse constituency nodes into arcs.

    The reference system in §9 achieves 87.47% F1 using this approach.
    The integrated model (§10) achieves 89.03% F1 by jointly modeling both
    representations instead of converting one to the other.
    """
    return list(hybrid.dependency_arcs)  # placeholder: return existing arcs unchanged


# ── Annotation methodology (Ch. 7–8) ──────────────────────────────────────────

class AnnotationMode(Enum):
    EXPERT        = "expert"        # single annotator; high quality; slow
    CROWDSOURCE   = "crowdsource"   # volunteer pool via corpus.quran.com
    SUPERVISED    = "supervised"    # crowdsource votes adjudicated by expert (§7)


@dataclass
class AnnotationDecision:
    """One resolved annotation judgment with provenance."""
    location:   QuranicLocation
    annotation: MorphologicalSegment
    mode:       AnnotationMode
    confidence: float   # 0.0–1.0; crowdsource votes normalized to majority fraction


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_quranic_location() -> None:
    # illustrates dot-notation addressing for sub-word tokens
    loc = QuranicLocation(sura=2, aya=5, word=3, token=1)
    assert loc.sura == 2 and loc.token == 1


def test_example_root_pattern_morphology() -> None:
    # illustrates root-and-pattern morphology (§5.2.2)
    tok = OrthographicToken(uthmani="كَتَبَ", buckwalter="kataba")
    seg = MorphologicalSegment(
        token=tok, pos=PartOfSpeech.VERB,
        root="k-t-b",     # writing root
        pattern="CaCaCa", # past-tense pattern
        lemma="kataba",
    )
    assert seg.root == "k-t-b"
    assert seg.pos == PartOfSpeech.VERB


def test_example_hybrid_representation() -> None:
    # illustrates the central representational contribution: combined dep + constituency
    t0 = OrthographicToken(uthmani="الله", buckwalter="Allh")
    t1 = OrthographicToken(uthmani="أكبر", buckwalter=">kbr")
    arc = DependencyArc(head=0, dependent=1, relation=DependencyRelation.PREDICATE)
    phrase = PhraseNode(label="S", children=[PhraseNode(label="NP", children=[0]), 1])
    sent = HybridSyntacticRepresentation(
        tokens=[t0, t1],
        dependency_arcs=[arc],
        phrase_tree=phrase,
    )
    assert len(sent.dependency_arcs) == 1
    assert sent.phrase_tree is not None


def test_example_ellipsis() -> None:
    # illustrates the paper's dropped-pronoun handling (§6.2.4)
    elided = EllipsisNode(position=0, reconstructed="huwa", category="PRON")
    assert elided.reconstructed == "huwa"


def test_example_f1_comparison() -> None:
    # captures the key quantitative result: hybrid > pure-dependency by ~1.6 F1 points
    pure_dependency_f1  = 87.47
    hybrid_integrated_f1 = 89.03
    assert hybrid_integrated_f1 > pure_dependency_f1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Buckwalter transliteration table — character-level lookup;
#            captures no structural idea beyond the schema above
# uncovered: feature-vector construction for the statistical parser — ML
#            implementation detail; the hybrid representation is the contribution
# uncovered: Unicode normalization and Tanzil project processing (§4.2.2) —
#            engineering pipeline; not the paper's intellectual contribution
# uncovered: historical Arabic grammar schools (Basran vs. Kufan, §3.3.2) —
#            historiographic context; no data structure to model
# uncovered: crowdsourcing voting algorithm — adjudication heuristic described
#            qualitatively; no formal algorithm to translate to code
