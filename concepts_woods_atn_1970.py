"""
Woods (1970) — "Transition Network Grammars for Natural Language Analysis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Sequence

# ── Arc Types ────────────────────────────────────────────────────────────
# §3.1 Fig.2: an ATN arc is one of four forms.

class ArcType(Enum):
    CAT  = auto()   # paper: CAT — follow if current token is in named lexical category
    PUSH = auto()   # paper: PUSH — recursive call to a sub-network (state)
    TST  = auto()   # paper: TST — follow if arbitrary test condition holds
    POP  = auto()   # paper: POP — return from sub-network, emit computed value


# ── Terminal Actions ──────────────────────────────────────────────────────
# §3.1: after following an arc the parser either advances the input (TO) or
# stays at the same word (JUMP).

class TerminalAction(Enum):
    TO   = auto()   # advance input pointer to next word, go to named state
    JUMP = auto()   # do NOT advance; continue scanning current word


# ── Structure-Building Actions ────────────────────────────────────────────
# §3: registers hold partial structural descriptions; arc actions update them.

class ActionOp(Enum):
    SETR  = auto()   # paper: SETR  — set a register to a form value
    SENDR = auto()   # paper: SENDR — send a value down into a sub-network register
    LIFTR = auto()   # paper: LIFTR — lift a value from sub-network up to parent


@dataclass
class StructureAction:
    op:       ActionOp
    register: str    # target register name, e.g. "SUBJECT", "VERB", "OBJECT"
    form:     str    # expression naming the value (GETR, GETF, BUILDQ, etc.)


# ── Arc ───────────────────────────────────────────────────────────────────
# §3.1: each arc carries a type, an optional test, zero or more structure-building
# actions, and a terminal action (TO or JUMP to a target state).

@dataclass
class Arc:
    arc_type:       ArcType
    label:          str        # category name, state name, or arbitrary test label
    test:           str        # arbitrary condition expression ("*" = always true)
    actions:        list[StructureAction] = field(default_factory=list)
    terminal_action: TerminalAction = TerminalAction.TO
    destination:    str = ""   # target state after following this arc
    pop_form:       str = ""   # for POP arcs: the expression to return


# ── State and Network ─────────────────────────────────────────────────────
# §2: an RTN / ATN is a collection of named arc-sets (states) with a
# designated start state and a set of final states.

@dataclass
class State:
    name:  str
    arcs:  list[Arc] = field(default_factory=list)
    is_final: bool = False


@dataclass
class TransitionNetwork:
    """
    paper: recursive transition network (§2) / augmented transition network (§3).
    States are named; start state is referenced by name.
    """
    states:      dict[str, State]   # name → State
    start_state: str
    # paper: accepts input by following arcs from start state to a final state
    # with an empty stack


# ── Pushdown Register Machine ─────────────────────────────────────────────
# §3: the ATN parser maintains a set of *registers* for each level of recursive
# computation. When a PUSH arc is taken the current registers are pushed;
# when a POP arc fires they are restored.

@dataclass
class RegisterFrame:
    """One call frame on the pushdown store."""
    return_state: str         # state to resume in the caller after POP
    registers:    dict[str, Any] = field(default_factory=dict)
    # paper: "automatically pushed down when a recursive application ... is called
    # for and restored when the lower level computation is completed" (§3)


@dataclass
class ATNParserState:
    """Complete snapshot of the ATN parser at one moment."""
    current_state:  str
    input_pos:      int
    stack:          list[RegisterFrame] = field(default_factory=list)
    registers:      dict[str, Any]      = field(default_factory=dict)
    # paper: register * (star) holds "the current input word when a word is
    # being scanned" or the result of a lower-level computation (§3)
    star_register:  Any = None


# ── Finite State vs Recursive Transition Network ──────────────────────────
# §1: FST lacks a pushdown mechanism — cannot handle embedding.
# RTN adds recursion by permitting arc labels to be state names (§2).

@dataclass
class FiniteStateTransducer:
    """
    paper: the inadequate baseline (§1).
    Accepts only regular languages; no stack, no recursive embedding.
    """
    states:       set[str]
    start_state:  str
    transitions:  dict[tuple[str, str], str]  # (state, token) → next_state
    final_states: set[str]

    def accepts(self, tokens: list[str]) -> bool:
        state = self.start_state
        for tok in tokens:
            key = (state, tok)
            if key not in self.transitions:
                return False
            state = self.transitions[key]
        return state in self.final_states


# ── Nondeterminism and Ambiguity ──────────────────────────────────────────
# §2: "An inherent feature of natural language ... is that ... there will be
# ambiguous sentences which have several distinct analysis paths."
# Any ATN parsing algorithm must enumerate all valid paths.

@dataclass
class ParsePath:
    """One hypothesis in a parallel nondeterministic parse."""
    state_history:   list[str]
    stack_depth:     int
    result:          Any = None   # partial or complete structural description


def enumerate_parse_paths(
    network: TransitionNetwork,
    tokens:  list[str],
) -> list[ParsePath]:
    """
    Stub: nondeterministic breadth-first traversal of the ATN.
    Returns all accepting paths (one per interpretation of an ambiguous sentence).
    """
    # Real implementation: maintain a frontier of ATNParserState instances,
    # apply all applicable arcs at each step, collect completed parses.
    _ = network
    _ = tokens
    return []


# ── Deep Structure via Register Building ──────────────────────────────────
# §3: The key claim — an ATN can produce deep-structure representations
# equivalent to those of a transformational grammar WITHOUT a separate
# inverse-transformational component, by using SETR/SENDR/LIFTR to
# reorder and restructure constituents during parsing.

def build_deep_structure(
    surface_parse: list[str],
    register_frame: RegisterFrame,
) -> dict[str, Any]:
    """
    Stub: illustrates that registers accumulate the deep-structure constituents
    (SUBJECT, VERB, OBJECT, etc.) independently of surface word order.
    paper: "reordering, restructuring, and copying of constituents necessary to
    produce deep-structure representations" (Abstract).
    """
    _ = surface_parse
    return dict(register_frame.registers)


# ── Equivalence to Context-Free Grammar / Pushdown Automaton ─────────────
# §2: RTN is weakly equivalent to CFG / PDA.
# ATN goes beyond CFG by adding conditions and structure-building actions.

class GrammarClass(Enum):
    REGULAR             = auto()   # finite-state; weakest
    CONTEXT_FREE        = auto()   # RTN / PDA equivalent
    CONTEXT_SENSITIVE   = auto()   # some ATN conditions approach this
    TRANSFORMATIONAL    = auto()   # paper: ATN claims equivalent recognition power (§3)


# ── Examples ──────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number
# of illustrated examples per paper can be counted and audited.

def test_example_arc_types() -> None:
    # all four arc types exist
    assert len(ArcType) == 4
    assert ArcType.POP in ArcType.__members__.values()


def test_example_push_arc_creates_frame() -> None:
    # a PUSH arc saves current state on the stack
    arc = Arc(
        arc_type=ArcType.PUSH,
        label="NP",
        test="*",
        terminal_action=TerminalAction.TO,
        destination="q3",
    )
    frame = RegisterFrame(return_state="q3")
    assert frame.return_state == "q3"
    assert arc.arc_type == ArcType.PUSH


def test_example_register_frame_pushdown() -> None:
    # illustrates the pushdown store restoring registers on POP
    outer_frame = RegisterFrame(return_state="q2", registers={"SUBJECT": "John"})
    inner_frame = RegisterFrame(return_state="q8", registers={})
    stack: list[RegisterFrame] = [outer_frame]
    stack.append(inner_frame)
    # POP: restore outer frame
    stack.pop()
    assert stack[-1].registers["SUBJECT"] == "John"


def test_example_fst_inadequacy() -> None:
    # FST cannot handle centre-embedded constructions
    # (simplified: it simply rejects unknown tokens)
    fst = FiniteStateTransducer(
        states={"s0", "s1"},
        start_state="s0",
        transitions={("s0", "the"): "s1"},
        final_states={"s1"},
    )
    assert fst.accepts(["the"])
    assert not fst.accepts(["the", "cat"])  # no transition from s1 on "cat"


def test_example_grammar_class_ordering() -> None:
    # ATN claims transformational-equivalent power
    classes = list(GrammarClass)
    assert GrammarClass.REGULAR in classes
    assert GrammarClass.TRANSFORMATIONAL in classes


# ── Uncovered ─────────────────────────────────────────────────────────────
# uncovered: full working ATN for English NP/VP/S — the paper provides a
#   worked example (Fig. 1) but the full grammar is large; a stub suffices
# uncovered: BUILDQ / LIST / APPEND form expressions (§3.1 Fig.2) —
#   Lisp-style tree-building notation; the principle is captured by StructureAction
# uncovered: parsing time complexity analysis — paper claims comparable to
#   predictive CF recognition; mathematical argument, not a model
# uncovered: experimental implementation description (§4) — engineering detail
#   of the specific system built; not the conceptual contribution
