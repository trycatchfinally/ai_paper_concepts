"""
Kadvany (2016) — "Pāṇini's Grammar and Modern Computation"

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

# ── Chomsky hierarchy placement ───────────────────────────────────────────────

class GrammarPower(Enum):
    """Chomsky hierarchy levels relevant to the paper's computational claims (§3)."""
    REGULAR             = auto()   # Type 3 — finite automata
    CONTEXT_FREE        = auto()   # Type 2 — push-down automata
    CONTEXT_SENSITIVE   = auto()   # Type 1 — linear-bounded automata; grammar proper
    UNRESTRICTED        = auto()   # Type 0 — Turing-complete; metalanguage scope

# Kadvany's central claim: the grammar's *object rules* are context-sensitive,
# but the *metalanguage* has unrestricted (Turing-complete) scope via Post's theorem (§3).
GRAMMAR_OBJECT_POWER:     GrammarPower = GrammarPower.CONTEXT_SENSITIVE
GRAMMAR_META_POWER:       GrammarPower = GrammarPower.UNRESTRICTED

# ── Phoneme inventory: Śivasūtras ─────────────────────────────────────────────

# Pāṇini's finite symbol set organized as 14 rows of phonemes.
# Auxiliary markers (in bold in the paper) delimit sublists; paper calls them 'it' (§2).
# The list below is a schematic transcription — diacritics simplified for ASCII.
SIVASUTRAS: list[str] = [
    "a i u N",          # row 1: short vowels + marker N
    "r l K",            # row 2: r, l + marker K
    "e o NG",           # row 3: diphthongs + marker NG
    "ai au C",          # row 4: long diphthongs + marker C
    "ha ya va ra T",    # row 5: semivowels/h + marker T
    "la N",             # row 6: lateral + marker N
    "nya ma nga na na M",  # row 7: nasals + marker M
    "jha bha NY",       # row 8
    "gha dha dha S",    # row 9
    "ja ba ga da da SH",# row 10
    "kha pha cha tha tha ca ta ta V",  # row 11: unvoiced stops
    "ka pa Y",          # row 12: velar + labial stop + marker Y
    "sha sa sa R",      # row 13: sibilants + marker R
    "ha L",             # row 14: aspirate + final marker L
]

@dataclass
class Pratyahara:
    """Named sublist of phonemes identified by start and end markers.

    paper: prātyāhāra — a sublabel formed by taking a phoneme name plus the
    marker at the endpoint of the desired sublist, skipping the markers themselves (§3).
    Example: ik = {i, u, r, l}; ac = {a, i, u, r, l, e, o, ai, au}.
    """
    name:    str         # paper: abbreviated label, e.g. 'ik', 'ac', 'yan'
    members: list[str]   # terminal phonemes in the sublist

# Two pratyaharas needed for the canonical context-sensitive sandhi rule iko yan aci (§3):
IK  = Pratyahara(name="ik",  members=["i", "u", "r", "l"])
YAN = Pratyahara(name="yan", members=["y", "v", "r", "l"])
AC  = Pratyahara(name="ac",  members=["a", "i", "u", "r", "l", "e", "o", "ai", "au"])

# ── Auxiliary markers (anubandha / it) ────────────────────────────────────────

@dataclass
class Anubandha:
    """Auxiliary / non-terminal marker appended to an intermediate expression.

    paper: anubandha, or 'it' — a Sanskrit phoneme used as a metalinguistic
    control symbol rather than a phonological one. Retained until explicitly
    deleted by a later rule. Equivalent to Post's auxiliary symbols in S* (§3).
    """
    symbol:   str          # the Sanskrit phoneme repurposed as a marker
    terminal: bool = False # True once the marker is deleted and the sound is 'real'

# ── Karaka roles (functional syntax) ──────────────────────────────────────────

class Karaka(Enum):
    """Six deep-case role categories that initiate a derivation.

    paper: kāraka — roles assigned to nominal expressions relative to a verbal root.
    Kiparsky: 'a little drama consisting of an action with different participants' (§2).
    """
    AGENT      = auto()   # kartā — the doer (Devadatta)
    PATIENT    = auto()   # karman — the object affected (rice)
    INSTRUMENT = auto()   # karana — the means (firewood)
    LOCATION   = auto()   # adhikarana — the locus (pot)
    SOURCE     = auto()   # apādāna — point of departure
    RECIPIENT  = auto()   # sampradāna — the beneficiary (Yajñadatta)

# ── Sanskrit case endings as kāraka markers ───────────────────────────────────

class CaseEnding(Enum):
    """Sanskrit grammatical cases; in Pāṇini's metalanguage these encode rule roles.

    For context-sensitive rule encoding: genitive marks A (what is replaced),
    nominative marks B (the replacement), ablative marks C (preceding context),
    locative marks D (following context). See §3, sūtra 6.1.77 iko yan aci.
    """
    NOMINATIVE  = "su"   # B: substitute for A
    ACCUSATIVE  = "am"
    INSTRUMENTAL= "bhis"
    DATIVE      = "ne"   # ṅe — recipient role (Yajñadatta)
    ABLATIVE    = "ni5"  # C: preceding context / source
    GENITIVE    = "as"   # A: what is to be substituted
    LOCATIVE    = "ni"   # ṅi — D: following context / location (pot)

# ── Context-sensitive rule ────────────────────────────────────────────────────

@dataclass
class ContextSensitiveRule:
    """Rewrite rule of the form A → B / C __ D.

    paper: expressed using kāraka case endings on pratyahara names so the sūtra
    is a Sanskrit sentence.  'Pāṇini's operational rules are generally [context-
    sensitive] substitution rules' (Joshi 2009, cited in §3).

    A: phoneme(s) to replace  (genitive case on their pratyahara name)
    B: replacement phoneme(s) (nominative case)
    C: left context            (ablative case; None = empty)
    D: right context           (locative case; None = empty)
    """
    A:        Pratyahara
    B:        Pratyahara
    C:        Optional[Pratyahara] = None   # left context; paper: pūrva 'preceding'
    D:        Optional[Pratyahara] = None   # right context; paper: para 'following'
    sutra_id: str = ""                      # e.g. "6.1.77"

# Canonical example from §3: iko yan aci (sūtra 6.1.77)
# i/u/r/l → y/v/r/l  when followed by any vowel (ac).
IKO_YAN_ACI = ContextSensitiveRule(
    A        = IK,
    B        = YAN,
    C        = None,
    D        = AC,
    sutra_id = "6.1.77",
)

# ── Sūtra types ────────────────────────────────────────────────────────────────

class SutraKind(Enum):
    """Classification of rule types within the Ashtadhyayi (§3, footnote 16).

    paper:
    - samjñā   — definitional / categorical rule
    - vidhi    — operational / derivational rule
    - paribhāṣā — metarule guiding rule application
    - adhikāra  — heading rule announcing a domain
    """
    DEFINITION  = "samjna"    # introduces a named category
    OPERATIONAL = "vidhi"     # rewrites an intermediate expression
    METARULE    = "paribhasa" # governs rule precedence, conflict resolution
    HEADING     = "adhikara"  # marks scope for following rules (anuvrtti)

@dataclass
class Sutra:
    """A single versified mnemonic rule in the Ashtadhyayi.

    The grammar contains ~4000 sūtras organized as 8 books (Ashtadhyayi).
    Indexed as book.chapter.number (b.c.n). Terse — intended for memorization
    and oral recitation; vrtti commentary spells out the intended rule (§3).
    """
    index:   str       # e.g. "6.1.77"
    text:    str       # the compressed Sanskrit mnemonic
    kind:    SutraKind
    scope:   str = ""  # heading under which this sūtra falls (anuvrtti)

# ── Derivation state ───────────────────────────────────────────────────────────

@dataclass
class Symbol:
    """A single element in an intermediate expression string.

    paper: terminal = ordinary Sanskrit phoneme/morpheme;
           non-terminal = anubandha marker awaiting deletion.
    """
    value:       str
    is_terminal: bool  # False while an anubandha marker is still active

@dataclass
class Expression:
    """An intermediate string during a grammatical derivation.

    paper: comparable to an intermediate expression E being rewritten as E'
    via rule application (§2). Derivations are non-deterministic — multiple
    rules may apply; grammar does not resolve ambiguity algorithmically.
    """
    symbols: list[Symbol] = field(default_factory=list)

    def terminals_only(self) -> list[str]:
        """Return only terminal symbols — the 'finished' phonemic string."""
        return [s.value for s in self.symbols if s.is_terminal]

@dataclass
class KarakaAssignment:
    """Initial derivation setup: stems/roots paired with their kāraka roles.

    paper: free word order means the initial set is unordered {roots + stems};
    kāraka marking begins the formal derivation process (§2, Figure 1 sketch).
    Example sentence: devadatta odanam yajñadattāya sthālyāṃ kāṣṭhaiḥ pacati.
    """
    role:  Karaka
    lexem: str   # Sanskrit root or stem, e.g. "pac" (cook), "devadatta"

COOKING_SENTENCE_KARAKA: list[KarakaAssignment] = [
    KarakaAssignment(Karaka.AGENT,      "devadatta"),
    KarakaAssignment(Karaka.PATIENT,    "odana"),     # rice
    KarakaAssignment(Karaka.INSTRUMENT, "kastha"),    # firewood
    KarakaAssignment(Karaka.LOCATION,   "sthali"),    # pot
    KarakaAssignment(Karaka.RECIPIENT,  "yajnadatta"),
    KarakaAssignment(Karaka.AGENT,      "pac"),       # verbal root: cook
]

# ── Post production / rewrite system ──────────────────────────────────────────

@dataclass
class PostProduction:
    """A single production rule in Post's canonical rewrite formalism (§3).

    paper: Post showed any rewrite system over symbol set S can be normalized
    using an extended S* with auxiliary symbols and affixing rules gX → Xh.
    This is the modern rediscovery of Pāṇini's anubandha technique (§3).
    """
    left:  str   # fixed string g; may be empty
    var:   str   # variable X ranging over strings in S*
    right: str   # fixed string h; may be empty

    def apply(self, tape: str) -> str:
        """Attempt to match and rewrite. Returns unchanged tape on no match."""
        pattern = self.left + tape + self.right   # naive linear scan stub
        _ = pattern  # pseudocode: real matching scans all positions
        return tape  # stub — runtime correctness not required

@dataclass
class PostSystem:
    """A set of Post productions forming a rewrite system (§3).

    Post's canonical form theorem: any effective procedure can be expressed as
    a Post system.  Consequence: Pāṇini's metalanguage, which has the same
    auxiliary-symbol technique, inherits the same universality (§3).
    """
    alphabet:    list[str]                # finite symbol set S
    auxiliaries: list[str]                # extended markers in S* — anubandha equivalents
    axiom:       str                      # starting string
    productions: list[PostProduction]

# Palindrome example from §1 (paper's own illustration):
# p is a non-terminal marker; a/b/c are terminals.
PALINDROME_SYSTEM = PostSystem(
    alphabet     = ["a", "b", "c"],
    auxiliaries  = ["p"],
    axiom        = "pa",   # or pb / pc / p for the null palindrome
    productions  = [
        PostProduction("p", "X", "a -> paXa"),  # pX → paXa  (stub label)
        PostProduction("p", "X", "b -> pbXb"),
        PostProduction("p", "X", "c -> pcXc"),
        PostProduction("p", "X", "-> X"),        # final: drop marker p
    ],
)

# ── Phonemic hierarchy (linguistic levels) ─────────────────────────────────────

@dataclass
class LinguisticLevel:
    """One tier in Pāṇini's hierarchy of symbolic representations (§2).

    paper: 'tiered hierarchy of progressively more powerful representations' —
    sounds → phonemes → morphemes → words/sentences.
    """
    name:    str
    inputs:  str   # what this level processes
    outputs: str   # what it produces

PANINI_HIERARCHY: list[LinguisticLevel] = [
    LinguisticLevel("phonology",   "physical sounds",          "discrete phonemes"),
    LinguisticLevel("morphology",  "phonemes",                 "meaningful morphemes"),
    LinguisticLevel("syntax",      "morphemes + stems + roots","words and sentences"),
]

# ── Metalanguage bootstrapping ─────────────────────────────────────────────────

@dataclass
class MetalanguageBootstrap:
    """Pāṇini's technique for defining the metalanguage through the object language.

    paper (§2, §3): affixing resources of Sanskrit itself are generalized to
    describe Sanskrit — object language becomes metalanguage.  Modern parallels:
    - Gödel: number theory defines its own metalanguage via arithmetization.
    - C++ compiler written in C++.
    - Turing's universal machine describes other machines.
    Pāṇini's version is oral, not inscriptional (§1).
    """
    object_language:  str   # "spoken Sanskrit"
    meta_technique:   str   # "Sanskrit case endings applied to phoneme-list names"
    modern_analogue:  str   # e.g. "Post rewrite systems / BNF"

PANINI_BOOTSTRAP = MetalanguageBootstrap(
    object_language = "spoken Sanskrit",
    meta_technique  = "kāraka case endings on prātyāhāra names as rule positions",
    modern_analogue = "Post canonical form / Backus-Naur Form",
)

# ── Phonemic hypothesis ────────────────────────────────────────────────────────

@dataclass
class PhonemicHypothesis:
    """Kadvany's conjecture about the cognitive dependence on alphabetic writing (§4).

    Claim: facile perception and manipulation of discrete phonemes requires
    alphabetic inscriptional technology.  Consequence: Pāṇini's grammar —
    though formulated for oral recitation — almost surely relied on lost
    alphabetic writing aids during composition.
    Broader implication: all generative computing languages inherit this
    dependence on duality-of-patterning principles first expressed by alphabets.
    """
    thesis:       str
    evidence:     list[str]
    implication:  str

PHONEMIC_HYPOTHESIS = PhonemicHypothesis(
    thesis = (
        "Alphabetic writing is required to conceptualize phonemes "
        "as linguistic building blocks (Lord-Parry-Goody thesis narrowed)"
    ),
    evidence = [
        "Phonemes have no discrete physical signature in continuous speech waveforms",
        "Portuguese nonliteracy study (Morais et al. 1986): nonliterates fail phoneme tasks",
        "Dehaene: grapheme-phoneme awareness develops together; neither precedes the other",
    ],
    implication = (
        "Modern computing languages, grounded in finite discrete symbol sets, "
        "implicitly depend on alphabetic duality-of-patterning principles"
    ),
)

# ── Sandhi rules ───────────────────────────────────────────────────────────────

@dataclass
class SandhiRule:
    """Phonological adjustment rule applied at the end of derivation (§2).

    paper: sandhi rules smooth adjacent phoneme boundaries in the derived string
    to approximate fluent speech.  Comparable to English plural allomorphs:
    boy+s → /boyz/ vs. cat+s → /cats/.
    Applied after all anubandha markers are deleted.
    """
    context_left:  str   # preceding phoneme environment
    context_right: str   # following phoneme environment
    input_sound:   str
    output_sound:  str

# ── pada: a fully certified word ──────────────────────────────────────────────

class PadaEnding(Enum):
    """Two suffix classes that certify a fully derived Sanskrit word (§2).

    paper: pada is a word ending with exactly one of sup (21 nominal case
    endings: 7 cases × singular/dual/plural) or tiṅ (18 verbal endings:
    2 subsets × 3 persons × 3 numbers).
    """
    SUP = "sup"   # nominal: 7 cases × 3 numbers = 21 endings
    TIN = "tin"   # verbal:  2 sets × 3 persons × 3 numbers = 18 endings

@dataclass
class Pada:
    """A fully derived Sanskrit word certified by the grammar.

    paper: pada certifies grammatical well-formedness; may retain its final
    marker to serve as input to a compound (recursive reuse) (§2).
    """
    string:        str
    ending_class:  PadaEnding
    retain_marker: bool = False   # True → available as input to a compound (dvandva, etc.)

# ── Lakhava (economy) principle ───────────────────────────────────────────────

@dataclass
class EconomyConstraint:
    """Pāṇini's principle of lāghava: minimize the number of symbols in the grammar.

    paper: 'Pāṇini's overall motivation is one of economic efficiency (lāghava),
    rationally motivated by the oral codification of the grammar' (Kiparsky 2005,
    cited in §3).  Non-deterministic rule formulation reduces grammar size;
    heading rules (adhikāra) propagate assumptions by anuvrtti rather than
    restating them.
    """
    goal:    str
    devices: list[str]

LAGHAVA = EconomyConstraint(
    goal = "minimize sūtra count for oral memorability",
    devices = [
        "non-deterministic alternatives collapse multiple rules into one",
        "anuvrtti: heading rule scope inherited by subsequent sūtras",
        "prātyāhāra: one label names an entire sublist of phonemes",
        "anubandha: single marker encodes many derivational states",
    ],
)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sivasutra_sublist() -> None:
    # Illustrates how a prātyāhāra names a sublist of the Śivasūtras.
    # ik = {i, u, r, l}; used as the A position in sūtra 6.1.77.
    assert IK.name == "ik"
    assert "i" in IK.members
    assert "u" in IK.members
    vowel_set = AC.members
    # ik is a strict subset of ac (the full vowel set)
    assert all(m in vowel_set for m in IK.members)

def test_example_context_sensitive_rule() -> None:
    # Illustrates iko yan aci (6.1.77): i/u/r/l → y/v/r/l before any vowel.
    rule = IKO_YAN_ACI
    assert rule.A.name  == "ik"
    assert rule.B.name  == "yan"
    assert rule.C is None          # no left context
    assert rule.D is not None
    assert rule.D.name  == "ac"
    assert rule.sutra_id == "6.1.77"

def test_example_karaka_sentence_setup() -> None:
    # Illustrates derivation initialization: six kāraka roles for the
    # cooking sentence (§2, Figure 1).
    roles = {ka.role for ka in COOKING_SENTENCE_KARAKA}
    assert Karaka.AGENT      in roles
    assert Karaka.PATIENT     in roles
    assert Karaka.INSTRUMENT  in roles
    assert Karaka.LOCATION    in roles
    assert Karaka.RECIPIENT   in roles

def test_example_post_palindrome_system() -> None:
    # Illustrates Post production system for three-letter palindromes (§1).
    sys = PALINDROME_SYSTEM
    assert "p" in sys.auxiliaries         # p is the non-terminal marker
    assert "a" in sys.alphabet
    # Productions include the terminal rule that drops p:
    terminal_rules = [p for p in sys.productions if "-> X" in p.right]
    assert len(terminal_rules) == 1

def test_example_anubandha_lifecycle() -> None:
    # Illustrates an auxiliary marker being active and then deleted.
    marker = Anubandha(symbol="ng", terminal=False)   # ṅ in the paper
    assert not marker.terminal
    # After rule application deletes it:
    marker.terminal = True
    assert marker.terminal

def test_example_pada_certification() -> None:
    # A fully derived verbal form: pac-śap-tip → pacati after sandhi + marker deletion.
    word = Pada(string="pacati", ending_class=PadaEnding.TIN, retain_marker=False)
    assert word.ending_class == PadaEnding.TIN
    # 18 possible tiṅ endings: 2 sets × 3 persons × 3 numbers
    assert 2 * 3 * 3 == 18

def test_example_grammar_power_claim() -> None:
    # Paper's central claim: object rules are context-sensitive (Type 1);
    # metalanguage has unrestricted (Type 0 / Turing-complete) power.
    assert GRAMMAR_OBJECT_POWER == GrammarPower.CONTEXT_SENSITIVE
    assert GRAMMAR_META_POWER   == GrammarPower.UNRESTRICTED

def test_example_phonemic_hypothesis() -> None:
    # Illustrates the phonemic hypothesis structure.
    ph = PHONEMIC_HYPOTHESIS
    assert len(ph.evidence) == 3
    assert "Morais" in ph.evidence[1]   # the controlled literacy study

def test_example_bootstrapping() -> None:
    # Illustrates Pāṇini's metalanguage bootstrapping via object language devices.
    b = PANINI_BOOTSTRAP
    assert "kāraka" in b.meta_technique
    assert "Backus-Naur" in b.modern_analogue

def test_example_laghava_devices() -> None:
    # Illustrates the lāghava (economy) principle and its grammatical devices.
    assert "anuvrtti" in LAGHAVA.devices[1]
    assert "prātyāhāra" in LAGHAVA.devices[2]

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Śivasūtra optimality proof (Petersen 2004) — mathematical
#            analysis of the 42-sublist structure; code adds no insight over the theorem
# uncovered: Backus-Naur Form grammar rules — well-known CS concept; paper treats
#            BNF only as a parallel/comparison, not a contribution
# uncovered: complete derivation of 'devadatta odanam ... pacati' — 50+ substeps
#            across 8 books; pseudocode would be longer than the paper itself
# uncovered: Post's normal-form equivalence proof (Post 1943) — mathematical proof;
#            paper cites the result without deriving it
# uncovered: dvandva / tatpuruṣa / bahuvrīhi compound formation — Sanskrit-specific
#            syntax; the paper discusses compounding briefly as an example of
#            recursion, not as a primary contribution
# uncovered: Dehaene neural-recruitment model of reading — cognitive neuroscience;
#            cited as evidence for the phonemic hypothesis, not a formal model
# uncovered: vrtti commentary structure — oral tradition that glosses sūtras;
#            mentioned for context but not formalized by the paper
