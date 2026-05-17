"""
Gulwani (2011) — "Automating String Processing in Spreadsheets Using Input-Output Examples"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Union


# ── Problem setting: FlashFill ────────────────────────────────────────────────
# §1: Microsoft Excel end-users need to transform strings but can't program.
# They describe desired transformations via input-output examples.
# System synthesizes a program consistent with those examples automatically.
# Key properties: real-time (<0.1s), 1–4 rounds of interaction, noise-tolerant.

InputState = dict[str, str]    # variable name → string value (spreadsheet columns)
OutputStr  = str


# ── String expression language ────────────────────────────────────────────────
# §3: the language is expressive enough for real spreadsheet tasks yet
# restrictive enough for efficient synthesis.
# Top-level: Switch((b1,e1), ..., (bn,en)) — dispatch on boolean conditions.
# Trace expression e: Concatenate(f1, ..., fn) — concatenate atomic pieces.
# Atomic expression f: SubStr | ConstStr | Loop.

class SpecialToken(str, Enum):
    START   = "StartTok"  # matches beginning of string
    END     = "EndTok"    # matches end of string

class CharClass(str, Enum):
    NUMERIC    = "NumTok"       # [0-9]+
    ALPHA      = "AlphTok"      # [a-zA-Z]+
    LOWERCASE  = "LowerTok"     # [a-z]+
    UPPERCASE  = "UpperTok"     # [A-Z]+
    ALPHANUM   = "AlphNumTok"   # alphanumeric+
    WHITESPACE = "SpaceTok"     # whitespace+
    NON_SPACE  = "NonSpaceTok"  # non-whitespace+
    ALL        = "CharTok"      # any character+
    # Also: ¬C+ (sequences NOT in class C), and per-special-character tokens
    HYPHEN     = "HyphenTok"    # hyphen character
    DOT        = "DotTok"       # period character
    SLASH      = "SlashTok"     # slash character
    COMMA      = "CommaTok"     # comma character
    LPAREN     = "LeftParenTok" # left parenthesis
    RPAREN     = "RightParenTok"# right parenthesis


Token = Union[CharClass, SpecialToken]

# §3.1: a regular expression is a sequence of tokens TokenSeq(T1, ..., Tn).
# Restricted Kleene star: T+ only (one or more), not T* (zero or more).
# No disjunction inside regexes — conditionals at the top level recover some expressivity.

@dataclass(frozen=True)
class RegexTok:
    tokens: tuple[Token, ...]   # TokenSeq(T1, ..., Tn)


# ── Position expressions ──────────────────────────────────────────────────────
# §3.1: a position identifies an index within a string.
# CPos(k): k-th index from left (k≥0) or right (k<0).
# Pos(r1, r2, c): index t such that r1 matches suffix of s[0:t-1]
#                 and r2 matches prefix of s[t:], and t is the c-th such match.

@dataclass(frozen=True)
class CPos:
    """Absolute position by index. (§3.1)"""
    k: int   # k ≥ 0 → from left; k < 0 → from right


@dataclass(frozen=True)
class Pos:
    """
    Regex-anchored position. (§3.1)
    Pos(r1, r2, c): c-th position where r1 ends and r2 begins.
    c > 0 → count from left; c < 0 → count from right.
    """
    r1: RegexTok   # left context regex
    r2: RegexTok   # right context regex
    c:  int        # occurrence count (non-zero)


Position = Union[CPos, Pos]


# ── Atomic expressions ────────────────────────────────────────────────────────
# §3.1–§3.2:
#   SubStr(v_i, p1, p2): substring of variable v_i from position p1 to p2-1.
#   ConstStr(s): literal constant string.
#   Loop(λw: e): concatenate e evaluated at w=1,2,...,n until e(n+1)=⊥.

@dataclass(frozen=True)
class SubStr:
    """Substring extraction using position expressions. (§3.1)"""
    var:  str       # v_i — name of input variable (spreadsheet column)
    pos1: Position  # start position p1
    pos2: Position  # end position p2 (exclusive — result is s[p1:p2])


@dataclass(frozen=True)
class ConstStr:
    """Constant string literal. (§3.1)"""
    value: str


@dataclass(frozen=True)
class Loop:
    """
    Loop(λw: e): concatenate e(1) ‖ e(2) ‖ ... until e(n+1) = ⊥. (§3.2)
    w is a bound integer variable; e is a trace expression that uses w.
    Example: extract all uppercase letters →
      Loop(λw: Concatenate(SubStr2(v1, UpperTok, w)))
    """
    body: "TraceExpr"   # the trace expression e (references bound variable w)


AtomicExpr = Union[SubStr, ConstStr, Loop]


# ── Trace expression and full program ────────────────────────────────────────
# §3: e = Concatenate(f1, ..., fn) where each f_i is an atomic expression.
# A program P maps InputState → string.

@dataclass(frozen=True)
class TraceExpr:
    parts: tuple[AtomicExpr, ...]   # Concatenate(f1, ..., fn)


# ── Boolean predicates (for Switch) ──────────────────────────────────────────
# §3.3: Match(v_i, r, k) is true iff v_i contains ≥ k occurrences of regex r.
# Boolean expression b is in DNF: disjunction of conjunctions of predicates.

@dataclass(frozen=True)
class MatchPred:
    """Match(v_i, r, k): v_i contains ≥ k matches of r. (§3.3)"""
    var:   str      # variable name
    regex: RegexTok
    count: int = 1  # k; default = 1 (at least one match)


@dataclass(frozen=True)
class NotMatchPred:
    inner: MatchPred   # negation of Match


Predicate  = Union[MatchPred, NotMatchPred]
Conjunct   = tuple[Predicate, ...]   # d = π_1 ∧ ... ∧ π_n
BoolExpr   = tuple[Conjunct, ...]    # b = d_1 ∨ ... ∨ d_n


@dataclass(frozen=True)
class SwitchBranch:
    condition: BoolExpr
    result:    TraceExpr


@dataclass(frozen=True)
class Program:
    """Top-level string program: Switch((b1,e1),...,(bn,en)). (§3)"""
    branches: tuple[SwitchBranch, ...]


# ── Version space algebra (DAG representation) ───────────────────────────────
# §4.1: the synthesis algorithm maintains a *set* of consistent programs,
# not a single program. This set can be exponentially large; the DAG represents
# it compactly.
#
# Key operations on version space sets:
#   - Size: count programs in the set (Figure 5 in paper)
#   - Intersect: compute programs consistent with multiple examples (Figure 4)
#
# The DAG structure:
#   Nodes = output string positions; edges = possible atomic expressions
#   connecting two positions. An edge label = a *set* of atomic expressions
#   that can generate the substring between those positions.
#   A path from source to target = one possible trace (concatenation).

@dataclass
class DAGEdgeLabel:
    """
    Set of atomic expressions for one edge in the trace DAG. (§4.1 Figure 3)
    In practice this is a set of SubStr/ConstStr/Loop; we use a list here.
    """
    atomic_exprs: list[AtomicExpr]

    def size(self) -> int:
        """Size contribution from this edge to total program count. (§4.1 Figure 5)"""
        return len(self.atomic_exprs)


@dataclass
class TraceDAG:
    """
    DAG over output string positions representing all consistent trace expressions.
    (§4.3 GenerateStr procedure)
    Nodes: positions 0..len(output). Edge (i,j) represents substrings s[i:j].
    """
    n_nodes: int                             # len(output_string) + 1
    edges:   dict[tuple[int, int], DAGEdgeLabel] = field(default_factory=dict)

    def add_edge(self, start: int, end: int, exprs: list[AtomicExpr]) -> None:
        key = (start, end)
        if key in self.edges:
            self.edges[key].atomic_exprs.extend(exprs)
        else:
            self.edges[key] = DAGEdgeLabel(exprs)

    def total_trace_count(self) -> int:
        """Approximate count of trace expressions via path counting in DAG."""
        # In paper: product of edge sizes along each path × number of paths.
        # Full computation requires DP over the DAG; we just return edge count here.
        return sum(e.size() for e in self.edges.values())


# ── Intersection of version spaces ───────────────────────────────────────────
# §4.1 (Figure 4): to find programs consistent with multiple I/O examples,
# intersect their DAGs. Only expressions that generate the right output for
# ALL examples survive.
# DAG intersection ≈ product automaton construction (like regular language intersection).

def intersect_cpos(p1: CPos, p2: CPos) -> CPos | None:
    """Intersect two absolute positions; they must agree. (§4.1 Figure 4 eq. 2)"""
    return p1 if p1.k == p2.k else None


# ── Token indistinguishability ────────────────────────────────────────────────
# §4.2: for a given string s, many tokens match the same set of positions.
# Definition: T1 ≅ T2 w.r.t. s iff they have identical match positions in s.
# This equivalence partitions tokens; only one representative per partition
# needs to be tried when constructing position expressions.
# Reduces search space dramatically without losing completeness.

def token_match_positions(string: str, char_class: CharClass) -> frozenset[tuple[int, int]]:
    """
    Return all (start, end) spans matching the token's character class.
    Used to define indistinguishability. (§4.2)
    Stub: returns a frozenset for comparison purposes.
    """
    # In practice, use regex to find all non-overlapping maximal spans
    return frozenset()   # placeholder — real implementation uses re module


def are_indistinguishable(
    t1: CharClass,
    t2: CharClass,
    string: str,
) -> bool:
    """T1 ≅ T2 w.r.t. s: same match positions in s. (§4.2 Definition 1)"""
    return token_match_positions(string, t1) == token_match_positions(string, t2)


# ── Top-level synthesis algorithm ─────────────────────────────────────────────
# §4 (Figure 7): GenerateStringProgram procedure.
# Step 1: For each (σ, s) pair, call GenerateStr(σ, s) → TraceDAG.
# Step 2: GeneratePartition: group examples that can share a single trace expression
#         (intersection of their trace DAGs is non-empty). Minimize partition count.
# Step 3: GenerateBoolClassifier: learn Boolean conditions separating partitions.
# Return: Switch program with one branch per partition.

@dataclass
class SynthesisProblem:
    examples: list[tuple[InputState, OutputStr]]   # the I/O examples

    def n_examples(self) -> int:
        return len(self.examples)


# ── Ranking and noise handling ────────────────────────────────────────────────
# §5 (extensions):
# - Ranking: the version space may contain multiple programs; rank by simplicity
#   (size of synthesized program) or likelihood given a prior over programs.
# - Noise detection: if examples are inconsistent, relax one example and report
#   the likely mistake to the user.
# - Active learning: identify inputs with multiple computational interpretations
#   and prompt user to provide output on those inputs (breaks ambiguity fastest).

@dataclass
class SynthesisResult:
    programs:         list[Program]   # ranked candidates (all consistent with examples)
    ambiguous_inputs: list[InputState]  # inputs on which programs disagree (active learning)
    noise_detected:   bool              # whether one example seems to be a mistake


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_substr_program_phone_extraction() -> None:
    # §3.1 Example 2: extract quantity from product name using Pos
    # SubStr(v1, Pos(ε, NumTok, 1), CPos(-1))
    # "extract from first number to end of string"
    prog = SubStr(
        var  = "v1",
        pos1 = Pos(r1=RegexTok((SpecialToken.START,)), r2=RegexTok((CharClass.NUMERIC,)), c=1),
        pos2 = CPos(-1),
    )
    assert prog.var == "v1"


def test_example_loop_abbreviation() -> None:
    # §3.2 Example 4: extract all uppercase letters → abbreviation
    # Loop(λw: Concatenate(SubStr2(v1, UpperTok, w)))
    # "International Business Machines" → "IBM"
    loop_body = TraceExpr(parts=(
        SubStr(
            var  = "v1",
            pos1 = Pos(r1=RegexTok((SpecialToken.START,)), r2=RegexTok((CharClass.UPPERCASE,)), c=1),
            pos2 = Pos(r1=RegexTok((CharClass.UPPERCASE,)), r2=RegexTok((SpecialToken.END,)), c=1),
        ),
    ))
    prog = Loop(body=loop_body)
    assert isinstance(prog.body, TraceExpr)


def test_example_conditional_date_parsing() -> None:
    # §3.3 Example 8: parse dates in multiple formats via Switch conditionals
    # Branch 1 (slash): b1 ≡ Match(v1, SlashTok), e1 = SubStr for MM/DD/YYYY
    # Branch 2 (dot):   b2 ≡ Match(v1, DotTok),   e2 = SubStr for DD.MM.YYYY
    b1 = ((MatchPred("v1", RegexTok((CharClass.SLASH,))),),)
    e1 = TraceExpr(parts=(SubStr("v1", Pos(RegexTok((SpecialToken.START,)), RegexTok(tuple()), 1), Pos(RegexTok(tuple()), RegexTok((CharClass.SLASH,)), 1)),))
    branch1 = SwitchBranch(condition=b1, result=e1)
    b2 = ((MatchPred("v1", RegexTok((CharClass.DOT,))),),)
    e2 = TraceExpr(parts=(SubStr("v1", Pos(RegexTok((CharClass.DOT,)), RegexTok(tuple()), 1), Pos(RegexTok(tuple()), RegexTok((CharClass.DOT,)), 2)),))
    branch2 = SwitchBranch(condition=b2, result=e2)
    prog = Program(branches=(branch1, branch2))
    assert len(prog.branches) == 2


def test_example_dag_size_representation() -> None:
    # §4.1 Figure 5: DAG represents exponentially many programs in polynomial space
    dag = TraceDAG(n_nodes=5)
    # Three edges each with multiple alternative expressions
    dag.add_edge(0, 2, [SubStr("v1", CPos(0), CPos(2)), SubStr("v1", CPos(0), Pos(RegexTok((CharClass.NUMERIC,)), RegexTok(tuple()), 1))])
    dag.add_edge(2, 3, [ConstStr("-")])
    dag.add_edge(3, 5, [SubStr("v1", CPos(3), CPos(5)), SubStr("v1", Pos(RegexTok(tuple()), RegexTok((CharClass.NUMERIC,)), 2), CPos(-1))])
    # Total paths: 2 × 1 × 2 = 4 programs represented compactly
    assert dag.total_trace_count() == 5   # sum of edge sizes (2+1+2)


def test_example_token_indistinguishability() -> None:
    # §4.2: NumTok and AlphNumTok may be indistinguishable on an all-digit string
    # On "12345": NumTok matches {(0,5)}, AlphNumTok matches {(0,5)} → indistinguishable
    # On "a1b2c": they have different match sets → distinguishable
    # Here we just check the API contract
    pos1 = token_match_positions("12345", CharClass.NUMERIC)
    pos2 = token_match_positions("12345", CharClass.ALPHANUM)
    _ = pos1 == pos2   # indistinguishable → True (on all-digit string)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GeneratePartition algorithm (§4.5.1) — greedy merging of example
#            partitions based on compatibility score; the version-space intersection
#            concept is modeled above; the greedy heuristic is implementation detail
# uncovered: GenerateBoolClassifier (§4.5.2) — learns a DNF formula to separate
#            partitions; standard Boolean concept learning, not the paper's core idea
# uncovered: GenerateLoop procedure (§4.4) — infers Loop bodies by guessing
#            positions k1, k2, k3 in the output and checking periodicity;
#            extension of DAG construction, not a new concept
# uncovered: D(e,n) counting recurrence (§4.2 Theorem 1) — used to compute
#            GenerateSubstring size bounds; mathematical analysis, not architecture
# uncovered: noise handling / ranking extensions (§5) — the core synthesis is
#            modeled above; ranking and noise are usability enhancements
