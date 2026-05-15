"""
Chomsky (1956) — "Three Models for the Description of Language"
IEEE Transactions on Information Theory
(concepts drawn from Kharbouch & Karam summary)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field


# ── Core abstraction: language ─────────────────────────────────────────────────
# §I: "Language... is a finite or infinite set of sentences each of finite length
# constructed from a finite alphabet, A, of symbols."

Symbol   = str
String   = tuple[Symbol, ...]     # paper: "string in A" — finite concatenation of symbols
Language = frozenset[String]      # paper: "language L" — frozenset models enumerable finite cases


# ── Model 1: Finite-State Markov Process ──────────────────────────────────────
# §II: "a finite-state grammar... consists of a finite number of states (Si) with
# transition symbols, aij, and a set C={(Si,Sj)} of connected states."
# Machine walks state-to-state, emitting one symbol per transition edge.

State = str

@dataclass
class FSM:
    states:      frozenset[State]                     # paper: {Si}
    transitions: dict[tuple[State, State], Symbol]    # paper: aij — symbol emitted on edge (Si,Sj)
    connected:   frozenset[tuple[State, State]]       # paper: C — allowed edges
    start:       State                                # initial state
    accept:      frozenset[State]                     # halting states


def fsm_generate(fsm: FSM, path: list[tuple[State, State]]) -> String:
    """
    Walk a predetermined sequence of edges, collecting emitted symbols (§II).
    Caller supplies the path to avoid nondeterminism; generation is left-to-right.
    """
    output: list[Symbol] = []
    for edge in path:
        if edge not in fsm.connected:
            raise ValueError(f"edge {edge} not in connected set C")
        output.append(fsm.transitions[edge])
    return tuple(output)


# ── Dependencies: the key limit of FSMs ───────────────────────────────────────
# §II: "(i,j)-dependency — replacing symbol at position i forces replacing symbol
# at position j to keep the string in L."
# An m-term dependency set requires a 2^m state FSM.
# If m grows without bound, no FSM exists for the language.

@dataclass(frozen=True)
class Dependency:
    i: int   # conditioning position (paper: αk — must precede j)
    j: int   # conditioned  position (paper: βk)

DependencySet = frozenset[Dependency]   # paper: D = {(α1,β1),...,(αm,βm)} — distinct, ordered


def states_required(dep_set: DependencySet) -> int:
    """Minimum FSM state count implied by a dependency set (§II: 2^m states)."""
    return int(2 ** len(dep_set))


# ── Non-finite-state languages ─────────────────────────────────────────────────
# §II: three languages that defeat any FSM — their dependency sets grow with n,
# so no fixed m can bound them.

def in_L1(s: String) -> bool:
    """L1 = {a^n b^n | n >= 1} — balanced counts require unbounded counter (§II)."""
    mid = len(s) // 2
    return (len(s) > 0
            and len(s) % 2 == 0
            and all(c == "a" for c in s[:mid])
            and all(c == "b" for c in s[mid:]))


def in_L2(s: String) -> bool:
    """L2 = {w + reverse(w)} — mirror image; FSM cannot match arbitrary reversal (§II)."""
    mid = len(s) // 2
    return len(s) > 0 and len(s) % 2 == 0 and s[:mid] == tuple(reversed(s[mid:]))


def in_L3(s: String) -> bool:
    """L3 = {w + w} — exact copy; FSM cannot hold w of unbounded length (§II)."""
    mid = len(s) // 2
    return len(s) > 0 and len(s) % 2 == 0 and s[:mid] == s[mid:]


# ── N-th order approximation failure ─────────────────────────────────────────
# §II: P(word | last n-1 words) assigns near-zero probability to both
#   "colorless green ideas sleep furiously"  (grammatical)
#   "furiously sleep ideas green colorless"  (ungrammatical)
# A grammar must distinguish them; statistical co-occurrence cannot.

NgramHistory = tuple[Symbol, ...]   # last n-1 words
NgramModel   = dict[tuple[NgramHistory, Symbol], float]   # paper: n-th order approximation


def ngram_probability(word: Symbol, context: NgramHistory, model: NgramModel) -> float:
    """P(word | context) — the n-th order approximation grammar (§II)."""
    return model.get((context, word), 0.0)


# ── Model 2: Phrase-Structure Grammar ─────────────────────────────────────────
# §III: grammar G = [Σ, F] where Σ is a set of initial strings and F is a finite
# set of rewrite rules. Each rule replaces a substring with another string.

NonTerminal = str   # abstract label — NP, VP, Sentence; not part of the target language
Terminal    = str   # surface symbol — actual word or morpheme in the language


@dataclass(frozen=True)
class RewriteRule:
    lhs: String   # paper: Xi — pattern to find; single symbol for CFG
    rhs: String   # paper: Yi — replacement


@dataclass
class PSG:
    vocab:   frozenset[Symbol]         # paper: Vp — full vocabulary (terminals + non-terminals)
    initial: frozenset[String]         # paper: Σ — seed strings, e.g. {("]", "Sentence", "]")}
    rules:   tuple[RewriteRule, ...]   # paper: F — ordered rule set


Derivation = list[String]   # paper: D = (S1,...,St) where Si+1 follows from Si via a rule in F


def apply_rule(rule: RewriteRule, s: String) -> String | None:
    """
    Find the first occurrence of rule.lhs in s and replace it with rule.rhs (§III).
    Returns None if lhs is not found.
    """
    lhs = rule.lhs
    n   = len(lhs)
    for i in range(len(s) - n + 1):
        if s[i:i+n] == lhs:
            return s[:i] + rule.rhs + s[i+n:]
    return None


def derive(grammar: PSG, rule_sequence: list[RewriteRule]) -> Derivation:
    """
    Apply rules in a fixed sequence from the first initial string (§III).
    `rule_sequence` encodes a deterministic derivation path D = (S1,...,St).
    """
    current: String = next(iter(grammar.initial))
    history: Derivation = [current]
    for rule in rule_sequence:
        result = apply_rule(rule, current)
        if result is None:
            raise ValueError(f"rule {rule} not applicable to {current}")
        current = result
        history.append(current)
    return history


# ── Parse tree: derivation history compressed into a tree ─────────────────────
# §III: "a tree that begins with the initial string and adds child branches when
# a rule is applied." Two derivations are equivalent iff they produce the same tree.

@dataclass
class ParseNode:
    label:    Symbol                           # non-terminal or terminal
    children: list[ParseNode] = field(default_factory=list)

ParseTree = ParseNode   # paper: phrase marker — encodes the full phrase structure


# ── Constructional homonymity ─────────────────────────────────────────────────
# §III: same surface string, two distinct parse trees → two meanings.
# Chomsky's quality criterion: homonymity is acceptable iff it reflects genuine
# semantic ambiguity (§III, "they are flying planes" worked example).

@dataclass(frozen=True)
class ConstructionalHomonymity:
    sentence: String      # ambiguous surface form
    tree_a:   ParseTree   # structural reading A (e.g. NP=they, VP=are flying, NP=planes)
    tree_b:   ParseTree   # structural reading B (e.g. NP=they, Verb=are, NP=flying planes)


# ── CFG vs CSG ────────────────────────────────────────────────────────────────
# §III: Context-Free Grammar constrains LHS to a single non-terminal symbol.
# Context-Sensitive Grammar allows context symbols on either side of the target.

def is_cfg_rule(rule: RewriteRule) -> bool:
    """CFG constraint: LHS is exactly one symbol (§III)."""
    return len(rule.lhs) == 1


def is_csg_rule(rule: RewriteRule) -> bool:
    """CSG: LHS has more than one symbol — context is encoded in the LHS (§III)."""
    return len(rule.lhs) > 1


# CFG grammar for L1 = {a^n b^n} — §III: "can capture all sentences in L1"
L1_GRAMMAR = PSG(
    vocab   = frozenset(["S", "a", "b", "]"]),
    initial = frozenset([("]", "S", "]")]),
    rules   = (
        RewriteRule(("S",), ("a", "S", "b")),   # recursive: S -> a S b (apply n-1 times)
        RewriteRule(("S",), ("a", "b")),          # base case: S -> a b   (apply once)
    ),
)

# CSG rules needed for L1,2,3 = {a^n b^n c^n} — §III: CFG cannot generate this
# Rule: c B -> B c  — move placeholder B rightward past c (context: surrounding symbols)
# Rule: B b -> b b  — collapse B into b (context: preceding B)
CSG_MOVE_B  = RewriteRule(("c", "B"), ("B", "c"))   # §III — context-sensitive reorder
CSG_MERGE_B = RewriteRule(("B", "b"), ("b", "b"))   # §III — context-sensitive collapse


# ── Model 3: Transformational Grammar ─────────────────────────────────────────
# §IV: three-level pipeline beyond phrase-structure alone.
#
#   Level 1  phrase-structure rules → terminal string (morphemes, possibly wrong order)
#   Level 2  transformational rules → correct surface morpheme order
#   Level 3  phonological rules     → phoneme string
#
# Requires "history of derivation" — information the current string alone does not carry.

@dataclass
class PhraseMarker:
    """
    §IV: encodes enough derivation history to reconstruct the parse tree.
    Shared across all equivalent derivations of a sentence.
    Transformational rules inspect the phrase marker, not just the string.
    """
    tree: ParseTree


@dataclass(frozen=True)
class TransformRule:
    """
    §IV: rewriting rule that operates on a phrase marker rather than a bare string.
    Needs to know which symbols played which roles earlier in the derivation.
    """
    name:        str             # e.g. "affix-hop", "passivize"
    obligatory:  bool            # paper: obligatory vs optional (§V)
    structural:  tuple[str, ...]    # structural description — pattern on phrase markers
    replacement: tuple[str, ...]    # structural change — output phrase structure


# Affix-hopping (§IV): Af v -> v Af
# Reorders affix class (en, ing, past) to follow verb stem — obligatory
AFFIX_HOP = TransformRule(
    name        = "affix-hop",
    obligatory  = True,                      # must apply; failure → ungrammatical
    structural  = ("Af", "v"),               # paper: Af = affix class, v = verb stem class
    replacement = ("v", "Af"),               # paper: "Af v -> v Af" (§IV)
)

# Passive transformation (§IV): NP1 Aux V NP2 -> NP2 Aux be en V by NP1
PASSIVIZE = TransformRule(
    name        = "passivize",
    obligatory  = False,                     # optional — kernel sentence remains grammatical
    structural  = ("NP", "Aux", "V", "NP"),
    replacement = ("NP", "Aux", "be", "en", "V", "by", "NP"),
)


# ── Morphological rewriting rules (§IV) ───────────────────────────────────────
# Applied during Level 2 to collapse discontinuous affix+stem pairs.
# Paper: have+past→had, will+past→would, take+ing→taking, be+en→been

@dataclass(frozen=True)
class MorphRule:
    stem:   str   # verb stem, e.g. "be", "have", "take", "will"
    affix:  str   # affix or tense marker, e.g. "en", "ing", "past"
    output: str   # collapsed surface form, e.g. "been", "taking", "had"


MORPH_RULES: tuple[MorphRule, ...] = (
    MorphRule("have",  "past", "had"    ),   # §IV: have + past -> had
    MorphRule("will",  "past", "would"  ),   # §IV: will + past -> would
    MorphRule("take",  "ing",  "taking" ),   # §IV: take + ing  -> taking
    MorphRule("be",    "en",   "been"   ),   # §IV: be   + en   -> been
)


def apply_morph(stem: str, affix: str, rules: tuple[MorphRule, ...]) -> str:
    """Look up a morphological rule; concatenate stem+affix if no rule matches (§IV)."""
    for rule in rules:
        if rule.stem == stem and rule.affix == affix:
            return rule.output
    return stem + affix


# ── Kernel sentences ───────────────────────────────────────────────────────────
# §V: applying only obligatory transforms to a terminal string produces the "kernel"
# — a small set of simple, active, declarative sentences.
# Any English sentence derives from a kernel sentence via optional transforms.
# Most semantic content lives in the kernel; optional transforms are largely meaning-preserving.

@dataclass
class GrammarPipeline:
    ps_rules:    tuple[RewriteRule, ...]     # Level 1: phrase-structure rules
    transforms:  tuple[TransformRule, ...]   # Level 2: obligatory + optional
    morph_rules: tuple[MorphRule, ...]       # Level 2 post-step: collapse affix+stem pairs
    phon_rules:  tuple[RewriteRule, ...]     # Level 3: morpheme -> phoneme (stub)


def kernel_sentences(pipeline: GrammarPipeline) -> list[String]:
    """
    Apply only obligatory transforms; collect resulting terminal strings (§V).
    Optional transforms are skipped — the output remains grammatical.
    """
    obligatory = [t for t in pipeline.transforms if t.obligatory]
    _ = obligatory   # structural application to phrase markers is stubbed (§IV complexity)
    return []        # stub — full tree-pattern matching is not the paper's focus


# ── Chomsky hierarchy: expressiveness ladder ───────────────────────────────────
# Implied by §II–IV, formalized later.
# Each tier adds a memory tier to the recognizing automaton.
#
#   REGULAR        — FSM: constant memory (current state only)
#   CONTEXT_FREE   — PDA: stack memory (push/pop for nested structure)
#   CONTEXT_SENS   — LBA: bounded tape (can read surrounding context)
#   UNRESTRICTED   — TM:  unbounded tape (arbitrary computation)

HIERARCHY: dict[str, int] = {
    "regular":         0,   # §II: finite-state — cannot balance counts or mirror
    "context_free":    1,   # §III CFG: can balance, cannot match triplets
    "context_sensitive": 2, # §III CSG: can match a^n b^n c^n
    "unrestricted":    3,   # §IV+: transformational grammar approaches this tier
}


def strictly_more_expressive(a: str, b: str) -> bool:
    """True if language class a can generate strictly more languages than b."""
    return HIERARCHY[a] > HIERARCHY[b]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_dependency_bound() -> None:
    # §II: 3 dependencies → 2^3 = 8 FSM states minimum
    deps = DependencySet({
        Dependency(0, 5),
        Dependency(1, 4),
        Dependency(2, 3),
    })
    assert states_required(deps) == 8


def test_example_L1_membership() -> None:
    # §II: L1 = {a^n b^n} — balanced counts; FSM cannot track unbounded n
    assert     in_L1(("a", "b"))
    assert     in_L1(("a", "a", "b", "b"))
    assert not in_L1(("a", "a", "b"))       # unbalanced
    assert not in_L1(("b", "a"))            # wrong order


def test_example_L2_mirror() -> None:
    # §II: L2 = {w + reverse(w)} — mirror; FSM cannot store w of arbitrary length
    assert     in_L2(("a", "b", "b", "a"))
    assert not in_L2(("a", "b", "a", "b"))   # copy, not mirror


def test_example_L3_copy() -> None:
    # §II: L3 = {w + w} — exact copy; FSM would need to remember all of w
    assert     in_L3(("a", "b", "a", "b"))
    assert not in_L3(("a", "b", "b", "a"))   # mirror, not copy


def test_example_ngram_collapses_grammaticality() -> None:
    # §II: Chomsky's "colorless green ideas" argument
    # Both orderings have near-zero n-gram probability; model treats them identically
    model: NgramModel = {}   # empty — all probabilities are 0.0
    grammatical   = ngram_probability("furiously", ("ideas",   "sleep"), model)
    ungrammatical = ngram_probability("sleep",     ("furiously", "ideas"), model)
    assert grammatical == ungrammatical == 0.0   # model cannot distinguish them


def test_example_cfg_vs_csg_rules() -> None:
    # §III: CFG rule has single-symbol LHS; CSG rule has multi-symbol LHS
    cfg_rule = L1_GRAMMAR.rules[0]   # ("S",) -> ("a","S","b") — single LHS symbol
    assert     is_cfg_rule(cfg_rule)
    assert not is_csg_rule(cfg_rule)
    assert not is_cfg_rule(CSG_MOVE_B)   # ("c","B") — two symbols, context-sensitive
    assert     is_csg_rule(CSG_MOVE_B)


def test_example_psg_derivation() -> None:
    # §III: derive "a a b b" from L1_GRAMMAR
    #   ] S ]  ->  ] a S b ]  ->  ] a a b b ]
    rule_seq = [
        L1_GRAMMAR.rules[0],   # S -> a S b  (once)
        L1_GRAMMAR.rules[1],   # S -> a b    (base case)
    ]
    d = derive(L1_GRAMMAR, rule_seq)
    assert d[0] == ("]", "S", "]")
    assert d[-1] == ("]", "a", "a", "b", "b", "]")


def test_example_equivalent_derivations() -> None:
    # §III: two derivations (D1 and D2) that differ only in rule-application order
    # but produce the same terminal string and the same parse tree → they are equivalent
    # Paper example: "the man took the book" (§III, figure 2)
    NP_rule    = RewriteRule(("NP",),   ("the", "man"))
    VP_rule    = RewriteRule(("VP",),   ("Verb", "NP"))
    S_rule     = RewriteRule(("Sentence",), ("NP", "VP"))
    Verb_rule  = RewriteRule(("Verb",), ("took",))
    NP2_rule   = RewriteRule(("NP",),   ("the", "book"))

    grammar = PSG(
        vocab   = frozenset(["Sentence","NP","VP","Verb","the","man","took","book","]"]),
        initial = frozenset([("]", "Sentence", "]")]),
        rules   = (S_rule, VP_rule, NP_rule, Verb_rule, NP2_rule),
    )

    # D1: expand NP before VP
    d1 = derive(grammar, [S_rule, VP_rule, NP_rule, Verb_rule, NP2_rule])
    # D2: expand VP before NP
    d2 = derive(grammar, [S_rule, NP_rule, VP_rule, Verb_rule, NP2_rule])

    assert d1[-1] == d2[-1]   # same terminal string — derivations are equivalent (§III)


def test_example_morph_rules() -> None:
    # §IV: morphological rewriting collapses discontinuous affix+stem pairs
    assert apply_morph("be",   "en",   MORPH_RULES) == "been"
    assert apply_morph("take", "ing",  MORPH_RULES) == "taking"
    assert apply_morph("have", "past", MORPH_RULES) == "had"
    assert apply_morph("will", "past", MORPH_RULES) == "would"
    assert apply_morph("eat",  "s",    MORPH_RULES) == "eats"   # no rule → concatenation


def test_example_obligatory_vs_optional() -> None:
    # §V: obligatory transforms define the kernel; optional ones produce surface variants
    # "the man ate the food" (kernel) → "was the food eaten by the man?" (optional transform)
    assert AFFIX_HOP.obligatory  is True    # must apply; omitting → ungrammatical
    assert PASSIVIZE.obligatory  is False   # may apply; kernel sentence is fine without it


def test_example_hierarchy_ordering() -> None:
    # §II–IV: each model tier is strictly more expressive than the one below it
    assert     strictly_more_expressive("context_free",    "regular")
    assert     strictly_more_expressive("context_sensitive", "context_free")
    assert     strictly_more_expressive("unrestricted",    "context_sensitive")
    assert not strictly_more_expressive("regular",         "context_free")


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: NFA/DFA simulation for fsm_accepts — the FSM section argues for FSM
#            *inadequacy*; a working recognizer does not add insight
# uncovered: nondeterministic rule selection in derive — the paper discusses multiple
#            derivations; modeling all paths requires a search tree, not a linear function
# uncovered: full structural description matching for TransformRule — applying transforms
#            requires parse-tree pattern matching on PhraseMarkers; paper describes the
#            mechanism informally, does not formalize the matcher
# uncovered: Level 3 phonological rules — paper names this tier but gives no examples;
#            morpheme→phoneme conversion is not the paper's contribution
# uncovered: semantic ambiguity criterion for ConstructionalHomonymity — paper defines it
#            informally ("native speaker judgement"); no formal test is specified
# uncovered: information-theoretic compression codec — §V.A sketches derivation-as-program
#            encoding and a lossy kernel-based codec; these are conjectures, not formal
#            models; the idea is captured in the hierarchy summary above
# uncovered: AEP-based kernel encoding — §V.A mentions asymptotic equipartition property;
#            deferred to information-theory literature, no mechanism specified in the paper
