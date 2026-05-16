"""
Chida and Kuramitsu (2017) — "Linear Parsing Expression Grammars"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Union

# ── PEG operators (§2.1) ─────────────────────────────────────────────────────
# A parsing expression is defined inductively over these operator types.
# PEGs differ from CFGs in that choice is *prioritized* (ordered) and
# repetition is *greedy* — both operators are deterministic.

PExpr = Union[
    "Literal",       # 'abc'  — exact string match
    "CharClass",     # [abc]  — one character from a set (sugar: a / b / c)
    "Any",           # .      — any single character
    "NonTerminal",   # A      — nonterminal application
    "Sequence",      # e1 e2  — sequential composition; backtracks if either fails
    "Choice",        # e1 / e2 — *prioritized* choice: try e1 first (§2.1)
    "ZeroOrMore",    # e*     — greedy zero-or-more repetition
    "Not",           # !e     — not-predicate: succeeds iff e fails, consumes nothing
    "Empty",         # ε      — always succeeds, consumes nothing
]

@dataclass
class Literal:
    text: str                        # paper: ' '  — matches exact input text

@dataclass
class CharClass:
    chars: frozenset[str]            # paper: [ ]  — sugar for a/b/.../c (§2.1)

@dataclass
class Any:
    pass                             # paper: .   — matches any single terminal

@dataclass
class NonTerminal:
    name: str                        # paper: A   — nonterminal application

@dataclass
class Sequence:
    left: PExpr
    right: PExpr                     # paper: e1 e2  — fails if either sub-expr fails

@dataclass
class Choice:
    left: PExpr
    right: PExpr                     # paper: e1 / e2  — prioritized (ordered) choice (§2.1)

@dataclass
class ZeroOrMore:
    expr: PExpr                      # paper: e*  — greedy; never fails (§2.1)

@dataclass
class Not:
    expr: PExpr                      # paper: !e  — syntactic predicate; no input consumed

@dataclass
class Empty:
    pass                             # paper: ε

# ── Syntactic sugars (§2.1) ───────────────────────────────────────────────────
# The paper defines several shorthands as derived operators.

def option(e: PExpr) -> PExpr:
    return Choice(e, Empty())        # e? = e / ε

def one_or_more(e: PExpr) -> PExpr:
    return Sequence(e, ZeroOrMore(e))  # e+ = e e*

def and_pred(e: PExpr) -> PExpr:
    return Not(Not(e))               # &e = !!e  (paper §2.1)

# ── PEG grammar (§2.1, §2.2) ─────────────────────────────────────────────────
# A PEG is a 4-tuple G = (N, Σ, P, e_s).

@dataclass
class PEG:
    nonterminals: frozenset[str]     # paper: N_G — finite set of nonterminals
    terminals: frozenset[str]        # paper: Σ   — finite alphabet
    rules: dict[str, PExpr]         # paper: P_G — mapping nonterminal → expression
    start: PExpr                     # paper: e_s — start expression

# ── Linear PEG (LPEG) definition (§2.2, Definition 1) ────────────────────────
# An LPEG is a PEG where every production rule uses only *linear* parsing
# expressions.  A linear expression restricts how nonterminals may appear:
# a nonterminal A may only appear as the *last* element in a sequence —
# it must not be followed by any other expression.  This right-linearity
# constraint is what makes LPEGs equivalent to DFAs.

# n-free expression: a parsing expression that contains NO nonterminals.
# (paper: p — "nonterminal-free parsing expression", §2.2)
NFreeExpr = Union[Empty, Literal, CharClass, Any, "NFreeSeq", "NFreeChoice",
                  "NFreeZeroOrMore", "NFreeNot"]

@dataclass
class NFreeSeq:
    left: NFreeExpr
    right: NFreeExpr

@dataclass
class NFreeChoice:
    left: NFreeExpr
    right: NFreeExpr

@dataclass
class NFreeZeroOrMore:
    expr: NFreeExpr

@dataclass
class NFreeNot:
    expr: NFreeExpr

# A linear parsing expression (paper: pe, Fig. 1 syntax of §2.2):
#   pe ::= p              (nonterminal-free)
#        | p A            (n-free prefix followed by a single nonterminal)
#        | p pe           (n-free prefix followed by a linear expression)
#        | pe / pe        (prioritized choice of two linear expressions)
#        | !pe  pe        (not-predicate guarding a linear expression)
LinearExpr = Union[
    "LinearNFree",        # case 1: just an n-free expression
    "LinearNFreeNT",      # case 2: n-free prefix then a nonterminal (tail call)
    "LinearNFreeSeq",     # case 3: n-free prefix then a recursive linear expr
    "LinearChoice",       # case 4: prioritized choice
    "LinearNotGuard",     # case 5: !pe  pe
]

@dataclass
class LinearNFree:
    expr: NFreeExpr

@dataclass
class LinearNFreeNT:
    prefix: NFreeExpr
    nonterminal: str     # A ∈ N_G; must be a tail call — nothing follows it

@dataclass
class LinearNFreeSeq:
    prefix: NFreeExpr
    continuation: "LinearExpr"

@dataclass
class LinearChoice:
    left: LinearExpr
    right: LinearExpr

@dataclass
class LinearNotGuard:
    guard: LinearExpr    # the !pe part
    body: LinearExpr     # the pe that follows

# An LPEG is exactly a PEG whose every rule maps to a LinearExpr.
@dataclass
class LPEG:
    nonterminals: frozenset[str]     # paper: N_G
    terminals: frozenset[str]        # paper: Σ
    rules: dict[str, LinearExpr]    # paper: P_G  — each value is a LinearExpr
    start: LinearExpr               # paper: e_s

# ── consume function / language semantics (§2.3) ──────────────────────────────
# The paper defines language recognition via a function  consume(e, x)
# that returns the set of *suffixes* of x that e can consume — or ∅ on
# total failure.  A string w is in L(G) iff ε ∈ consume(e_s, w).

def consume(expr: PExpr, text: str, rules: dict[str, PExpr]) -> set[str]:
    """Return the set of remaining suffixes after e matches a prefix of text."""
    if isinstance(expr, Empty):
        return {text}
    if isinstance(expr, Literal):
        if text.startswith(expr.text):
            return {text[len(expr.text):]}
        return set()
    if isinstance(expr, Any):
        if text:
            return {text[1:]}
        return set()
    if isinstance(expr, NonTerminal):
        return consume(rules[expr.name], text, rules)
    if isinstance(expr, Sequence):
        result: set[str] = set()
        for mid in consume(expr.left, text, rules):
            result |= consume(expr.right, mid, rules)
        return result
    if isinstance(expr, Choice):
        left_result = consume(expr.left, text, rules)
        if left_result:
            return left_result          # prioritized: use left if it succeeded
        return consume(expr.right, text, rules)
    if isinstance(expr, ZeroOrMore):
        # greedy: repeatedly consume until failure, then return current position
        current: set[str] = {text}
        while True:
            next_set: set[str] = set()
            for s in current:
                next_set |= consume(expr.expr, s, rules)
            if not next_set or next_set == current:
                break
            current = next_set
        return current
    if isinstance(expr, Not):
        if not consume(expr.expr, text, rules):
            return {text}              # !e succeeds (consumes nothing) if e fails
        return set()
    return set()

# ── LPEG → DFA equivalence (§3) ──────────────────────────────────────────────
# The main result: every LPEG recognizes a regular language, and the LPEG's
# right-linear structure maps directly onto DFA states.  The paper shows:
#   1. Each nonterminal A in an LPEG corresponds to a DFA state.
#   2. Transitions are labelled by n-free sub-expressions (terminal spans).
#   3. The not-predicate !pe corresponds to a Boolean complement operation
#      on the DFA — this is why the paper uses *Boolean Finite Automata* (BFA)
#      rather than plain DFAs as the intermediate representation (§3).

@dataclass
class DFAState:
    name: str
    is_accepting: bool = False

@dataclass
class DFATransition:
    from_state: str
    label: str           # single terminal character
    to_state: str

@dataclass
class DFA:
    states: list[DFAState]
    alphabet: frozenset[str]
    transitions: list[DFATransition]
    start: str
    accepting: frozenset[str]

def lpeg_to_dfa_stub(g: LPEG) -> DFA:
    """
    Stub for the LPEG→DFA conversion (§3, Algorithm 1 in the paper).
    The actual algorithm:
      1. Treats each nonterminal as a DFA state.
      2. Expands n-free prefixes into transition labels via the consume function.
      3. Handles !pe via complementation on intermediate BFA states.
    Correct conversion is undecidable for general PEGs (§1), but decidable by
    *syntactic* inspection for LPEGs because their right-linearity is checkable
    without evaluating the grammar.
    """
    raise NotImplementedError

# ── Syntactic linearity check (§2.2) ──────────────────────────────────────────
# Unlike the general PEG→DFA conversion (undecidable), checking whether a PEG
# is an LPEG is purely syntactic — no input evaluation required.

def is_linear_expr(expr: PExpr, nonterminals: frozenset[str]) -> bool:
    """Return True iff expr satisfies the linear-expression syntax of §2.2."""
    if isinstance(expr, (Empty, Literal, CharClass, Any)):
        return True                                   # n-free base cases
    if isinstance(expr, NonTerminal):
        return True                                   # bare nonterminal tail-call
    if isinstance(expr, Sequence):
        # right side must be linear; left must be n-free (no nonterminals)
        return (not _contains_nonterminal(expr.left, nonterminals) and
                is_linear_expr(expr.right, nonterminals))
    if isinstance(expr, Choice):
        return (is_linear_expr(expr.left, nonterminals) and
                is_linear_expr(expr.right, nonterminals))
    if isinstance(expr, Not):
        return is_linear_expr(expr.expr, nonterminals)
    if isinstance(expr, ZeroOrMore):
        # e* is only linear if e itself is n-free (otherwise it's not right-linear)
        return not _contains_nonterminal(expr.expr, nonterminals)
    return False

def _contains_nonterminal(expr: PExpr, nonterminals: frozenset[str]) -> bool:
    if isinstance(expr, NonTerminal):
        return expr.name in nonterminals
    if isinstance(expr, (Sequence, Choice)):
        return (_contains_nonterminal(expr.left, nonterminals) or
                _contains_nonterminal(expr.right, nonterminals))
    if isinstance(expr, (ZeroOrMore, Not)):
        return _contains_nonterminal(expr.expr, nonterminals)
    return False

def is_lpeg(g: PEG) -> bool:
    """Syntactic check: return True iff every rule in g is a linear expression."""
    return all(
        is_linear_expr(expr, g.nonterminals)
        for expr in g.rules.values()
    )

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_lpeg_is_regular() -> None:
    # Example 1 (§2.2): G = ({A,B}, {a,b,c}, {A ← aA / bB / c, B ← aB / bA / c}, A)
    # This is an LPEG because every nonterminal appears only as a tail call.
    rules: dict[str, PExpr] = {
        "A": Choice(Choice(Sequence(Literal("a"), NonTerminal("A")),
                           Sequence(Literal("b"), NonTerminal("B"))),
                    Literal("c")),
        "B": Choice(Choice(Sequence(Literal("a"), NonTerminal("B")),
                           Sequence(Literal("b"), NonTerminal("A"))),
                    Literal("c")),
    }
    g = PEG(frozenset({"A", "B"}), frozenset({"a", "b", "c"}), rules,
            NonTerminal("A"))
    assert is_lpeg(g)

def test_example_non_lpeg_detected() -> None:
    # Example 3 (§2.2): A ← aAa / B*, B ← aB / b  — NOT an LPEG
    # aAa violates linearity: A is followed by another 'a'.
    rules: dict[str, PExpr] = {
        "A": Choice(
                Sequence(Sequence(Literal("a"), NonTerminal("A")), Literal("a")),  # aAa
                ZeroOrMore(NonTerminal("B"))),    # B* — nonterminal inside ZeroOrMore
        "B": Choice(Sequence(Literal("a"), NonTerminal("B")), Literal("b")),
    }
    g = PEG(frozenset({"A", "B"}), frozenset({"a", "b"}), rules, NonTerminal("A"))
    assert not is_lpeg(g)

def test_example_consume_literal() -> None:
    # consume('abc', "abcdef", {}) should return {"def"}
    result = consume(Literal("abc"), "abcdef", {})
    assert result == {"def"}

def test_example_consume_not_predicate() -> None:
    # !('a') on "bcd" — 'a' fails to match, so !e succeeds and returns {"bcd"}
    result = consume(Not(Literal("a")), "bcd", {})
    assert result == {"bcd"}

def test_example_prioritized_choice() -> None:
    # 'a' / 'ab' on "ab" — prioritized: left branch matches 'a', returns {"b"}
    # (a CFG would allow both; PEG returns only the first match)
    result = consume(Choice(Literal("a"), Literal("ab")), "ab", {})
    assert result == {"b"}

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Boolean Finite Automata (BFA) intermediate representation — BFAs
#   extend DFAs with complement and intersection states; the paper uses them
#   to handle !e predicates during the LPEG→DFA conversion.  The construction
#   is intricate and graph-heavy; code would not add insight over the paper's
#   formal proofs.
# uncovered: packrat parsing integration — the paper discusses how LPEG's
#   DFA equivalence can speed up packrat parsers by eliminating backtracking
#   in recognized sub-expressions.  This is an engineering application of the
#   theory, not a new concept.
# uncovered: undecidability of general PEG→DFA conversion — this is a
#   computability argument (reduction from the halting problem); no code
#   illustration would be meaningful.
