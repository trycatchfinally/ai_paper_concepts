"""
Staal (1965) — "Euclid and Panini"

Compares two ancient formal methods: Euclid's axiomatic-deductive geometry
(Western mathematical tradition) and Panini's generative-substitutive Sanskrit
grammar (Indian grammatical tradition). Argues these represent distinct
computational paradigms — one starting from axioms and deriving theorems, the
other starting from a base form and applying ordered rewriting rules.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Sequence

# ── Euclid's axiomatic system ──────────────────────────────────────────────────

class PrincipleKind(Enum):
    DEFINITION  = auto()   # paper: horos — introduces a concept, no existence claim
    POSTULATE   = auto()   # paper: aitema — asserts or constructs existence
    AXIOM       = auto()   # paper: koine ennoia / axioma — self-evident, domain-general

@dataclass
class Principle:
    kind:    PrincipleKind
    content: str           # human-readable statement of the principle
    number:  int           # Euclid's numbering within its kind

@dataclass
class Proposition:
    number:  int
    content: str
    depends_on: list[int]  # indices into the proposition list (earlier results reused in proof)
    # paper §I: "each derivation consists of several steps, of which the most important
    # ones are construction (kataskeuē) and/or proof (apodeixis)"

@dataclass
class EuclideanSystem:
    """The three-layer structure of Euclid's Elements (§I)."""
    definitions:  list[Principle]   # paper: introduce concepts; no existence asserted
    postulates:   list[Principle]   # paper: introduce constructions / existence claims
    axioms:       list[Principle]   # paper: valid across all sciences (Aristotle)
    propositions: list[Proposition] # paper: derived by logical deduction from the above

    def derive(self, prop: Proposition) -> bool:
        """Check that all dependencies are already in the proposition list."""
        existing = {p.number for p in self.propositions}
        return all(dep in existing for dep in prop.depends_on)


# ── Independence and simplicity (Ockham's razor in Euclid) ────────────────────

@dataclass
class IndependenceCheck:
    """
    Paper §I: "each axiom must be independent from the others."
    Padoa's method — an axiom/category is independent if a model exists
    that satisfies all other axioms but violates this one.
    Proofs of independence later led to non-Euclidean geometries.
    """
    axiom_index: int
    countermodel: str   # description of a model where this axiom fails

def ockham(candidates: Sequence[Principle]) -> list[Principle]:
    """
    Stub for the simplicity / minimality criterion.
    Paper §I: "frustra fit per plura quod potest fieri per pauciora"
    (What can be done by fewer principles is done in vain by more).
    Applied by Euclid (fewest axioms), by Quine (economy in grammar/vocabulary),
    and echoed in Panini's laghava (concision) principle.
    """
    ...
    return list(candidates)   # placeholder — real pruning requires a proof-search


# ── Panini's sound inventory (Shiva Sutras / pratyahara device) ───────────────

# The grammar opens with an ordered list of sounds (phonemes).
# Ordering is not phonetic intuition — it is arranged so that later rules
# can compress multiple sounds into a single abbreviation (pratyahara).

SOUNDS: list[str] = [
    "a", "i", "u",          # short vowels — paper §II: "list starts a, i, u, e, o ..."
    "r̥", "l̥",              # vocalic r and l (Sanskrit-specific)
    "e", "o",
    "ai", "au",
    # consonant groups follow; each group ends with an indicatory marker (anubandha)
    # "k" and "n" below are metalanguage markers, not object-language sounds
]

# Indicatory markers used as metalanguage (anubandha / it-sounds)
MARKER_K = "k"   # paper §II: follows i u r̥ l̥ in the initial list → enables ik
MARKER_N = "n"   # paper §II: follows ya va ra la in the semi-vowel list → enables yan
MARKER_C = "c"   # paper §II: follows the last vowel (a) → enables ac (= all vowels)


# ── Pratyahara: compressed reference to sound classes ─────────────────────────

@dataclass
class Pratyahara:
    """
    Paper §II: "if in the list a sound A is followed by an indicatory sound B,
    C_B denotes C as well as the following sounds up to and including A."
    ik = i u r̥ l̥  (from i up to the sound before marker k)
    yan = ya va ra la
    ac = all vowels (a … last vowel before marker c)
    This is Panini's metalanguage compression device.
    """
    label: str              # e.g. "ik", "yan", "ac"
    members: list[str]      # the sounds this abbreviation expands to

IK  = Pratyahara("ik",  ["i", "u", "r̥", "l̥"])         # paper §II: semi-vowel triggers
YAN = Pratyahara("yan", ["y", "v", "r", "l"])           # paper §II: semi-vowel outputs
AC  = Pratyahara("ac",  ["a", "i", "u", "r̥", "l̥",     # paper §II: all vowels
                          "e", "o", "ai", "au"])


# ── Sutra types (parallel to Euclid's principle types) ────────────────────────

class SutraKind(Enum):
    VIDHI      = auto()   # paper §II: "sutras proper, or theorems" — describe linguistic facts
    SAMJNA     = auto()   # paper §II: "defining sutras" — introduce technical terms
    PARIBHASHA = auto()   # paper §II: "metatheorems" — explain how rules are applied

@dataclass
class Sutra:
    kind:    SutraKind
    label:   str           # compact Sanskrit notation, e.g. "iko yan aci"
    content: str           # English gloss
    number:  str           # Panini's numbering, e.g. "6.1.77"


# ── Substitution rule: iko yan aci ────────────────────────────────────────────

# The paper's worked example (§II): Panini 6.1.77
# Sandhi: dadhi + atra → dadhyatra  (i → y before a following vowel)
#         madhu + atra → madhvatra   (u → v)

IKO_YAN_ACI = Sutra(
    kind    = SutraKind.VIDHI,
    label   = "iko yan aci",
    content = "ik is replaced by yan if ac (a vowel) follows",
    number  = "6.1.77",
)
# Sanskrit case endings encode the metalinguistic relations:
#   ik  + genitive  → "what is replaced"
#   yan + nominative → "the replacement"
#   ac  + locative   → "the conditioning environment"
# Paper §II: "Panini expresses these relations by using the Sanskrit cases in a
# pregnant manner" — the case system IS the substitution notation.

SubstitutionRule = Callable[[str, str], str | None]  # input, context → output or None

def apply_iko_yan_aci(segment: str, following: str) -> str | None:
    """Apply Panini 6.1.77 to a single phoneme."""
    table = {"i": "y", "u": "v", "r̥": "r", "l̥": "l"}
    if segment in IK.members and following in AC.members:
        return table.get(segment)
    return None


# ── Ordered rule application and conflict resolution ──────────────────────────

@dataclass
class GrammarSystem:
    """
    Paper §II: rules are ordered; the ordering makes the consistency metatheorem work.
    """
    sound_list: list[str]   # initial inventory — defines pratyaharas
    sutras:     list[Sutra] # ordered sequence; order matters for conflict resolution

    # Paribhasa (metatheorem) for conflict: "vipratisedhe param karyam" — Panini 1.42
    # "In case of contradiction between two rules, the latter rule prevails."
    # Paper §II: "the rules of grammar are ordered in such a way that this metatheorem
    # is valid."

    def apply_first_matching(self, form: str) -> str:
        """Apply sutras in order; later rule wins on conflict (paribhasa)."""
        result = form
        for sutra in self.sutras:
            # stub — real phonological application requires full parsing
            _ = sutra
        return result


# ── Laghava: the concision (simplicity) criterion ────────────────────────────

@dataclass
class CompressionStep:
    """
    Paper §II: Panini compresses verbose statements into terse sutras through
    a sequence of abbreviation moves. The paper traces six steps for iko yan aci.
    """
    step:        int
    formulation: str   # the rule at this compression stage
    saving:      str   # what was eliminated and why

COMPRESSION_TRACE = [
    CompressionStep(1, 'i→y, u→v, r̥→r, l̥→l before heterogeneous vowel', 'verbose; four separate statements'),
    CompressionStep(2, 'i u r̥ l̥ → y v r l before heterogeneous vowel',    'listed as a set'),
    CompressionStep(3, 'ik → yan before heterogeneous vowel',               'pratyahara compression'),
    CompressionStep(4, 'ik → yan (in uninterrupted speech) if vowel follows', '"in uninterrupted speech" hoisted to a separate governing sutra (Panini 6.1.72)'),
    CompressionStep(5, 'ik → yan if vowel follows',                         '"heterogeneous" dropped: implied by conflict with the homogeneous-vowel rule (Panini 6.1.101)'),
    CompressionStep(6, 'iko yan aci',                                        'vowel class = ac; case endings encode metalinguistic relations; final sutra form'),
]
# Paper §II: "grammarians rejoice over the saving of the length of half a short
# vowel as over the birth of a son" (laghava as a governing aesthetic)


# ── Metalanguage vs. object language ─────────────────────────────────────────

@dataclass
class MetalanguageDevice:
    """
    Paper §II: Panini's grammar is written in a metalanguage about Sanskrit.
    Anubandha (indicatory) markers are metalanguage symbols — they do not appear
    in the object-language output; they are stripped after rules fire.
    Paper §II: "The elements k and n belong to the metalanguage."
    Paper §II: Panini "produced at an early date such logical distinctions as
    those between language and metalanguage, theorem and metatheorem,
    use and mention, which were discovered much later in Europe."
    """
    symbol:  str   # anubandha marker, e.g. "k", "n", "c"
    purpose: str   # what pratyahara boundary it marks

ANUBANDHA_MARKERS = [
    MetalanguageDevice("k", "marks end of ik class (vowels i u r̥ l̥)"),
    MetalanguageDevice("n", "marks end of yan class (semi-vowels y v r l)"),
    MetalanguageDevice("c", "marks end of ac class (all vowels)"),
]


# ── Comparing the two paradigms ───────────────────────────────────────────────

class FormalParadigm(Enum):
    AXIOMATIC_DEDUCTIVE   = auto()   # Euclid: definitions → axioms → derived theorems
    GENERATIVE_REWRITING  = auto()   # Panini: base form + ordered rules → well-formed output

@dataclass
class ParadigmComparison:
    """
    Paper §II (synthesis): both systems share structure despite different domains.
    The paper's key claim: "the difference reflects a distinction of object,
    not of structure."
    """
    dimension:     str
    euclid:        str
    panini:        str

COMPARISON_TABLE = [
    ParadigmComparison("starting point",    "definitions + postulates + axioms",   "initial sound list + sutra sequence"),
    ParadigmComparison("derivation target", "geometric propositions (theorems)",   "well-formed Sanskrit word forms"),
    ParadigmComparison("derivation method", "logical proof steps",                 "ordered rule application (substitution)"),
    ParadigmComparison("simplicity goal",   "fewest independent axioms",           "shortest sutra formulation (laghava)"),
    ParadigmComparison("metalanguage",      "implicit (logical connectives etc.)", "explicit (anubandha markers, case endings)"),
    ParadigmComparison("conflict rule",     "independence — axioms must not overlap", "latter rule wins (vipratisedhe param karyam)"),
    ParadigmComparison("philosophical echo","Aristotle's categories, Kant, Spinoza", "Yoga-sutra, Vaisesika, Indian logic"),
]


# ── Categories and grammatical roots ─────────────────────────────────────────

@dataclass
class CategorySystem:
    """
    Paper §I–II: Aristotle's logical categories were shaped by Greek syntax
    (Benveniste 1958); Vaisesika categories by Sanskrit grammar (Faddegon 1918).
    The parallel shows that both Western and Indian philosophical categories
    are implicit grammars of their natural languages.
    """
    tradition: str
    categories: list[str]
    grammatical_origin: str   # which syntactic feature underlies the category


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_euclidean_system() -> None:
    # Illustrates the three-layer structure of the Elements (§I)
    defn = Principle(PrincipleKind.DEFINITION, "A circle is ...", 15)
    post = Principle(PrincipleKind.POSTULATE,  "To describe a circle with any center and distance", 3)
    ax   = Principle(PrincipleKind.AXIOM,      "Things equal to the same thing are equal to one another", 1)
    prop = Proposition(1, "On a given finite straight line to construct an equilateral triangle", [])
    sys  = EuclideanSystem([defn], [post], [ax], [prop])
    assert sys.derive(prop)

def test_example_independence() -> None:
    # Illustrates Padoa's independence criterion; motivated non-Euclidean geometry (§I)
    check = IndependenceCheck(
        axiom_index   = 5,
        countermodel  = "Hyperbolic geometry satisfies axioms 1-4 but not the parallel postulate",
    )
    assert check.axiom_index == 5

def test_example_pratyahara_expansion() -> None:
    # Illustrates how a pratyahara compresses a set of sounds (§II)
    assert "i" in IK.members
    assert "u" in IK.members
    assert len(IK.members) == 4    # i u r̥ l̥

def test_example_iko_yan_aci() -> None:
    # Illustrates Panini 6.1.77: sandhi rule dadhi + atra → dadhyatra (§II)
    assert apply_iko_yan_aci("i", "a") == "y"   # dadhi atra → dadhy-atra
    assert apply_iko_yan_aci("u", "a") == "v"   # madhu atra → madhv-atra
    assert apply_iko_yan_aci("a", "a") is None  # "a" not in ik class

def test_example_compression_trace() -> None:
    # Illustrates the six-step laghava reduction to "iko yan aci" (§II)
    assert len(COMPRESSION_TRACE) == 6
    assert COMPRESSION_TRACE[-1].formulation == "iko yan aci"

def test_example_metalanguage_markers() -> None:
    # Illustrates anubandha markers as metalanguage symbols stripped after rule application (§II)
    symbols = {m.symbol for m in ANUBANDHA_MARKERS}
    assert "k" in symbols and "n" in symbols and "c" in symbols

def test_example_paradigm_comparison() -> None:
    # Illustrates the paper's synthesis: same logical structure, different object domain (§II)
    assert len(COMPARISON_TABLE) == 7
    dims = {c.dimension for c in COMPARISON_TABLE}
    assert "metalanguage" in dims
    assert "simplicity goal" in dims

def test_example_sutra_structure() -> None:
    # Illustrates the three sutra types parallel to Euclid's principles (§II)
    sutra_kinds = {s.kind for s in [IKO_YAN_ACI]}
    assert SutraKind.VIDHI in sutra_kinds

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: full Ashtadhyayi rule ordering — Panini's 3,959 sutras require a
#   complete ordered rule-application engine; the paper only sketches the method
# uncovered: Chomsky hierarchy connection — paper anticipates context-sensitive
#   rules in Panini (Staal 1965 companion paper); hierarchy classification not
#   modeled here (mathematical proof, not data structure)
# uncovered: Yoga-sutra analysis — paper briefly applies sutra method to
#   Patanjali's Yoga-sutra (§II end); philosophical content, not computational
# uncovered: Greek/Sanskrit cognate argument for category similarity — linguistic
#   genealogy argument; no computable structure to model
# uncovered: Spinoza's Ethica more geometrico — influence of Euclidean method on
#   Western philosophy traced through Proclus, Duns Scotus, Spinoza; historical
#   narrative, not algorithmic
# uncovered: length-of-proof tradeoff (§II) — Quine's infinite axiom list vs.
#   short derivations; formal proof-length theory not modeled
