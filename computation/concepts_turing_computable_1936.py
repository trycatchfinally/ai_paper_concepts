"""
Turing (1936) — "On Computable Numbers, with an Application to the Entscheidungsproblem"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum


# ── Symbol taxonomy ───────────────────────────────────────────────────────────
# §2: two kinds of symbols — "figures" (0 and 1) and "symbols of the second kind"
# (scratch marks used as working memory). Blank is the default state of a square.

class FigureSymbol(str, Enum):
    ZERO = "0"   # S1 in standard-form numbering (§5)
    ONE  = "1"   # S2


class ScratchSymbol(str, Enum):
    SCHWA = "e"  # ə — paper uses this as a left-end marker in machine II (§3)
    MARK  = "x"  # paper uses x as a temporary placeholder in machine II


# Tape cells hold any string; empty string represents blank (paper: "None" in tables, S0 in §5)
Sym = str


# ── Direction ─────────────────────────────────────────────────────────────────
# §1: "change the square which is being scanned, but only by shifting one place right or left"
# N (no move) is not in §1 but is needed for standard-form tables in §5.

class Direction(str, Enum):
    LEFT  = "L"
    RIGHT = "R"
    NONE  = "N"


# ── Transition ────────────────────────────────────────────────────────────────
# Paper calls each row a "behaviour" for a given configuration.
# §2 table format: (m-config, scanned-symbol) → (operations, final-m-config)
# Operations modeled as: write one symbol (or blank to erase), then move.

@dataclass(frozen=True)
class Transition:
    current_state:  str        # paper: m-configuration qn
    scanned_symbol: Sym        # paper: scanned symbol S(r); empty string = blank
    write_symbol:   Sym        # paper: Pa (print a) or E (erase = write blank)
    move:           Direction  # paper: L or R
    next_state:     str        # paper: final m-configuration


# ── Tape ──────────────────────────────────────────────────────────────────────
# §1: "tape divided into sections called squares, each capable of bearing a symbol"
# Modeled as a sparse dict; conceptually infinite in both directions.

@dataclass
class Tape:
    cells: dict[int, Sym] = field(default_factory=dict)  # position → symbol
    head:  int = 0                                        # paper: "scanned square"

    def read(self) -> Sym:
        return self.cells.get(self.head, "")  # unwritten square = blank

    def write(self, symbol: Sym) -> None:
        if symbol == "":
            self.cells.pop(self.head, None)   # erase restores blank
        else:
            self.cells[self.head] = symbol

    def shift(self, direction: Direction) -> None:
        if direction == Direction.RIGHT:
            self.head += 1
        elif direction == Direction.LEFT:
            self.head -= 1
        # NONE: head unchanged


# ── Turing Machine ─────────────────────────────────────────────────────────────
# §2: "automatic machine (a-machine) — motion completely determined by the configuration"
# Configuration = (m-config, scanned-symbol); transition table maps configurations to behaviours.

@dataclass
class TuringMachine:
    transitions: dict[tuple[str, Sym], Transition]  # (state, symbol) → Transition
    state:       str  = "q1"                         # §5: initial m-config is always q1
    tape:        Tape = field(default_factory=Tape)
    halted:      bool = False                        # paper: "circular" machine gets stuck

    def step(self) -> None:
        """Apply one transition; sets halted=True if no rule matches (stuck configuration)."""
        scanned = self.tape.read()
        # paper tables use a blank second-column entry to mean "any symbol" — model as "*" wildcard
        t = self.transitions.get((self.state, scanned)) \
            or self.transitions.get((self.state, "*"))
        if t is None:
            self.halted = True  # §2: circular — "reaches a configuration from which there is no possible move"
            return
        self.tape.write(t.write_symbol)
        self.tape.shift(t.move)
        self.state = t.next_state


# ── Complete Configuration ────────────────────────────────────────────────────
# §2: "the number of the scanned square, the complete sequence of all symbols on the tape,
#      and the m-configuration describe the complete configuration at that stage"
# Paper notation: write the tape contents with the m-config printed below the scanned square.

@dataclass(frozen=True)
class CompleteConfiguration:
    state:      str            # current m-configuration
    head:       int            # position of scanned square
    tape_cells: dict[int, Sym] # snapshot of all written squares; mutable dict in frozen class by convention


def snapshot(machine: TuringMachine) -> CompleteConfiguration:
    """Capture the current complete configuration (§2)."""
    return CompleteConfiguration(
        state=machine.state,
        head=machine.tape.head,
        tape_cells=dict(machine.tape.cells),  # copy; mutations to tape must not alias this
    )


# ── Circle-free vs Circular ───────────────────────────────────────────────────
# §2: A machine is "circle-free" if it prints infinitely many figure-symbols (0/1).
#     A machine is "circular" if it halts or loops without printing further figures.
#     A sequence is "computable" iff it can be computed by a circle-free machine.
#
# Detecting circle-free behaviour in general is the halting problem (§8).
# Here we just check whether a machine has printed a figure symbol recently.

def printed_figures(tape: Tape) -> list[Sym]:
    """Return all figure-symbols (0 or 1) currently on the tape."""
    return [v for v in tape.cells.values() if v in ("0", "1")]


# ── Standard Description (S.D.) ───────────────────────────────────────────────
# §5: encode a machine's transition table as a string over {A, C, D, L, R, N, ;}
# Encoding:
#   state  qi  → "D" + "A" * i          (e.g. q3  → "DAAA")
#   symbol Sj  → "D" + "C" * j          (e.g. S0=blank → "D", S1="0" → "DC", S2="1" → "DCC")
#   transition: qi Sj Sk dir qm → concat of their encodings
#   full S.D.: all transition encodings joined by ";"

# Canonical symbol→index mapping per §5 (blank=S0, 0=S1, 1=S2)
SYMBOL_INDEX: dict[Sym, int] = {"": 0, "0": 1, "1": 2, "x": 3, "e": 4}


def _encode_state(state: str, index: dict[str, int]) -> str:
    i = index[state]
    return "D" + "A" * i


def _encode_symbol(sym: Sym) -> str:
    j = SYMBOL_INDEX.get(sym, 0)
    return "D" + "C" * j


def to_standard_description(
    transitions: list[Transition],
    state_order: list[str],   # caller provides ordering; index 1 = q1, must include all states
) -> str:
    """Encode a transition table as its Standard Description string (§5)."""
    index = {state: i + 1 for i, state in enumerate(state_order)}  # 1-indexed per paper
    parts: list[str] = []
    for t in transitions:
        parts.append(
            _encode_state(t.current_state, index)
            + _encode_symbol(t.scanned_symbol)
            + _encode_symbol(t.write_symbol)
            + t.move.value                          # L, R, or N
            + _encode_state(t.next_state, index)
        )
    return ";".join(parts)


# ── Description Number (D.N.) ─────────────────────────────────────────────────
# §5: replace each letter in the S.D. with a digit, then read as a decimal integer.
# Substitution: A→1, C→2, D→3, L→4, R→5, N→6, ;→7
# "The D.N. determines the S.D. and the structure of the machine uniquely." (§5)
# Machine I from §3 has D.N. = 31332531173113353111731113322531111731111335317 (§5 example)

SD_TO_DIGIT: dict[str, str] = {"A": "1", "C": "2", "D": "3", "L": "4", "R": "5", "N": "6", ";": "7"}
DIGIT_TO_SD: dict[str, str] = {v: k for k, v in SD_TO_DIGIT.items()}


def to_description_number(sd: str) -> int:
    """Convert a Standard Description string to its Description Number (§5)."""
    return int("".join(SD_TO_DIGIT[ch] for ch in sd))


def from_description_number(dn: int) -> str:
    """Recover the Standard Description string from a Description Number (§5)."""
    return "".join(DIGIT_TO_SD[ch] for ch in str(dn))


# ── S.D. Parsing ──────────────────────────────────────────────────────────────
# Decode a single S.D. segment back into its five fields.
# Segment shape: <state-enc><sym-enc><sym-enc><dir><state-enc>
# Tokens are delimited by D-boundaries and direction characters.

SYMBOL_BY_INDEX: dict[int, Sym] = {0: "", 1: "0", 2: "1", 3: "x", 4: "e"}


def _decode_d_run(token: str) -> tuple[str, str]:
    """
    Decode a D-prefixed run to (kind, value).
    kind="state"  if tail is all A's → value = "q{count}"
    kind="symbol" if tail is all C's → value = canonical symbol string
    """
    if not token.startswith("D"):
        raise ValueError(f"Expected D-prefixed token, got: {token!r}")
    tail = token[1:]
    if not tail:
        return ("symbol", "")                              # D alone = S0 = blank
    if all(c == "A" for c in tail):
        return ("state", f"q{len(tail)}")
    if all(c == "C" for c in tail):
        return ("symbol", SYMBOL_BY_INDEX.get(len(tail), f"S{len(tail)}"))
    raise ValueError(f"Mixed A/C in token: {token!r}")


def _tokenize_sd_segment(seg: str) -> list[str]:
    """Split one S.D. segment into tokens on D-boundaries and direction characters."""
    tokens: list[str] = []
    buf = ""
    for ch in seg:
        if ch in ("L", "R", "N"):
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
        elif ch == "D" and buf:
            tokens.append(buf)
            buf = ch
        else:
            buf += ch
    if buf:
        tokens.append(buf)
    return tokens


def parse_sd_segment(seg: str) -> Transition:
    """Parse one semicolon-delimited S.D. segment into a Transition."""
    tokens = _tokenize_sd_segment(seg)
    if len(tokens) != 5:
        raise ValueError(f"Expected 5 tokens in segment {seg!r}, got {len(tokens)}: {tokens}")
    _, cur_state  = _decode_d_run(tokens[0])
    _, read_sym   = _decode_d_run(tokens[1])
    _, write_sym  = _decode_d_run(tokens[2])
    direction     = Direction(tokens[3])
    _, next_state = _decode_d_run(tokens[4])
    return Transition(cur_state, read_sym, write_sym, direction, next_state)


# ── Universal Machine (concept) ───────────────────────────────────────────────
# §6: "a single machine U which can be used to compute any computable sequence"
# U is supplied with a tape pre-loaded with the S.D. of some target machine M,
# then simulates M step-by-step by reading and interpreting M's rules from the tape.
#
# Key architectural insight (origin of the stored-program computer):
#   the program (transition table) is data written on the tape;
#   the machine reads and interprets it rather than having rules wired in.
#
# Full U implementation (§7) has a 40+-state table using complex m-functions.
# This class illustrates the decode-then-simulate idea without reproducing §7 in full.

@dataclass
class UniversalMachine:
    description_number: int  # D.N. of the target machine M; written at start of U's tape in §6

    def decode_sd(self) -> str:
        """Recover target machine's S.D. from the description number (§5 inverse)."""
        return from_description_number(self.description_number)

    def build_target_machine(self) -> TuringMachine:
        """
        Reconstruct the target TuringMachine from its description number.
        In §6, U does this by scanning and interpreting the S.D. on its own tape.
        """
        sd = self.decode_sd()
        transitions: dict[tuple[str, Sym], Transition] = {}
        for seg in sd.split(";"):
            if not seg:
                continue
            t = parse_sd_segment(seg)
            transitions[(t.current_state, t.scanned_symbol)] = t
        return TuringMachine(transitions=transitions)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_alternating_bits() -> None:
    # §3 Machine I: computes 0 1 0 1 0 1 ... on alternate squares
    # Paper states: b (q1), c (q2), e/ə (q3), f (q4) — paper names in comments
    trans: dict[tuple[str, Sym], Transition] = {
        ("q1", ""): Transition("q1", "", "0", Direction.RIGHT, "q2"),  # b, blank → P0 R → c
        ("q2", ""): Transition("q2", "", "",  Direction.RIGHT, "q3"),  # c, blank → R   → e
        ("q3", ""): Transition("q3", "", "1", Direction.RIGHT, "q4"),  # e, blank → P1 R → f
        ("q4", ""): Transition("q4", "", "",  Direction.RIGHT, "q1"),  # f, blank → R   → b
    }
    machine = TuringMachine(transitions=trans, state="q1")
    for _ in range(8):
        machine.step()
    figures = printed_figures(machine.tape)  # should contain ["0", "1", "0", "1"]
    _ = figures


def test_example_standard_description() -> None:
    # §5: encode Machine I's transition table as a Standard Description string
    # Paper gives: DADDCRDAA;DAADDRDAAA;DAAADDCCRDAAAA;DAAAADDRDA
    trans_list = [
        Transition("q1", "", "0", Direction.RIGHT, "q2"),
        Transition("q2", "", "",  Direction.RIGHT, "q3"),
        Transition("q3", "", "1", Direction.RIGHT, "q4"),
        Transition("q4", "", "",  Direction.RIGHT, "q1"),
    ]
    sd = to_standard_description(trans_list, state_order=["q1", "q2", "q3", "q4"])
    assert sd == "DADDCRDAA;DAADDRDAAA;DAAADDCCRDAAAA;DAAAADDRDA"


def test_example_description_number() -> None:
    # §5: convert Machine I's S.D. to its Description Number and back
    # Paper gives one D.N. as: 31332531173113353111731113322531111731111335317
    sd = "DADDCRDAA;DAADDRDAAA;DAAADDCCRDAAAA;DAAAADDRDA"
    dn = to_description_number(sd)
    recovered = from_description_number(dn)
    assert recovered == sd
    _ = dn  # dn == 31332531173113353111731113322531111731111335317 per paper (without trailing ;)


def test_example_universal_machine() -> None:
    # §6: U decodes a description number and reconstructs the target machine
    # Illustrates: the program-as-data / stored-program concept
    dn = 31332531173113353111731113322531111731111335317  # Machine I (§5)
    u = UniversalMachine(description_number=dn)
    target = u.build_target_machine()
    config = snapshot(target)
    _ = config


def test_example_complete_configuration_trace() -> None:
    # §2: "complete configuration" — step through Machine I and record each state
    # Paper shows configurations separated by colons, e.g. b: 0 : 0 (c) : 0 1 : ...
    trans: dict[tuple[str, Sym], Transition] = {
        ("q1", ""): Transition("q1", "", "0", Direction.RIGHT, "q2"),
        ("q2", ""): Transition("q2", "", "",  Direction.RIGHT, "q3"),
        ("q3", ""): Transition("q3", "", "1", Direction.RIGHT, "q4"),
        ("q4", ""): Transition("q4", "", "",  Direction.RIGHT, "q1"),
    }
    machine = TuringMachine(transitions=trans, state="q1")
    history: list[CompleteConfiguration] = []
    for _ in range(8):
        history.append(snapshot(machine))
        machine.step()
    _ = history  # each entry records tape + head + state at that moment


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: diagonal / halting proof (§8) — the key insight is a self-reference
#            argument (constructing a machine H that asks whether machines halt,
#            then applying H to itself); better grasped from the prose than from code
# uncovered: computable number classes — π, e, algebraic numbers, Bessel zeros (§9-10)
#            — mathematical existence proofs, not computational structures
# uncovered: skeleton tables / m-functions (§4) — a notational abbreviation system
#            for composing machines; the full U-machine table (§7) uses them heavily,
#            but they introduce no new computational concepts beyond Transition tables
# uncovered: λ-calculus equivalence appendix — Church's formalism is a separate
#            intellectual thread; the equivalence claim is the result, not something
#            usefully illustrated in a Python sketch
# uncovered: choice machines / c-machines (§2) — briefly mentioned; paper focuses on
#            a-machines; c-machines prefigure oracle Turing machines (later Turing 1939)
