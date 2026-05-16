"""
Menabrea (1843), translated with notes by Ada Augusta, Countess of Lovelace —
"Sketch of the Analytical Engine Invented by Charles Babbage"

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

# ── Two Core Principles of the Analytical Engine ──────────────────────────────
# 1. Every arithmetical calculation reduces to the four operations: +, -, *, /
# 2. Every analytical calculation reduces to computing coefficients for series terms.
# (Menabrea, "Resuming what we have explained…")

# ── The Store (Memory) ────────────────────────────────────────────────────────
# The Store (paper: *storehouse*) holds an indefinite number of columns of discs.
# Each column represents one Variable V₀, V₁, V₂, …                (Note B, Lovelace)
# Each disc can show any digit 0–9; a column of 40 discs = 40-digit number.
# A sign disc above each column indicates + or −.

@dataclass
class Disc:
    digit: int = 0    # paper: one disc on the column, shows digit 0–9
    def set(self, d: int) -> None:
        assert 0 <= d <= 9
        self.digit = d

@dataclass
class Variable:
    """One column in the Store — paper: V_n, a 'Variable column'."""
    index: int                          # paper: subscript n in Vₙ
    sign: int = 1                       # paper: sign disc above the column (+1 or -1)
    discs: list[Disc] = field(default_factory=lambda: [Disc() for _ in range(40)])
    # paper: upper index ^m V_n tracks how many times the value has been updated (Note D)
    update_count: int = 0              # paper: upper index; 0 when column holds zero

    def read(self) -> int:
        # paper: "the value on any Variable… used by the mill"
        value: int = sum(d.digit * (10 ** i) for i, d in enumerate(self.discs))
        return self.sign * value

    def write(self, value: int) -> None:
        # paper: Receiving-card causes a Variable to accept a result from the mill.
        self.sign = 1 if value >= 0 else -1
        abs_val = abs(value)
        for i, disc in enumerate(self.discs):
            disc.digit = (abs_val // (10 ** i)) % 10
        self.update_count += 1

    def zero(self) -> None:
        # paper: Zero Supply-card — "places zero on every disc"; used after last use.
        for disc in self.discs:
            disc.digit = 0
        self.update_count = 0   # update count returns to 0 when column is zeroed

@dataclass
class Store:
    """The store of Variables — paper: 'columns of Variables'."""
    variables: dict[int, Variable] = field(default_factory=dict)

    def get(self, index: int) -> Variable:
        if index not in self.variables:
            self.variables[index] = Variable(index=index)
        return self.variables[index]

# ── The Mill (Arithmetic Unit) ────────────────────────────────────────────────
# The Mill executes the four arithmetic operations on numbers transferred from
# the Store.  paper: "the mill is that portion of the machine which works"
# Numbers are transferred in, operated on, then result transferred back to Store.

class MillState(Enum):
    IDLE       = "idle"
    ADDING     = "adding"
    SUBTRACTING = "subtracting"
    MULTIPLYING = "multiplying"
    DIVIDING   = "dividing"

@dataclass
class Mill:
    """Arithmetic unit — paper: the 'mill'."""
    state: MillState = MillState.IDLE
    accumulator_a: int = 0   # first operand
    accumulator_b: int = 0   # second operand

    def set_state(self, op: MillState) -> None:
        # paper: Operation-card throws mill into one of the operating states (Note B)
        self.state = op

    def receive(self, a: int, b: int) -> None:
        # paper: numbers "transferred to the mill" when Supplying Variable-card fires
        self.accumulator_a = a
        self.accumulator_b = b

    def execute(self) -> int:
        # paper: "the first four operations of arithmetic can be performed
        #         in a direct manner through the intervention of the machine"
        if self.state == MillState.ADDING:
            return self.accumulator_a + self.accumulator_b
        elif self.state == MillState.SUBTRACTING:
            return self.accumulator_a - self.accumulator_b
        elif self.state == MillState.MULTIPLYING:
            return self.accumulator_a * self.accumulator_b
        elif self.state == MillState.DIVIDING:
            if self.accumulator_b == 0:
                raise ZeroDivisionError("division by zero — paper: bell signal and halt")
            return self.accumulator_a // self.accumulator_b
        raise ValueError(f"mill in unexpected state: {self.state}")

# ── Operation Cards ───────────────────────────────────────────────────────────
# Operation cards determine *which* operation the mill performs.     (Menabrea)
# Variable cards determine *which* columns supply and receive.       (Note B, Lovelace)
# paper: "the cards are merely a translation of algebraical formulæ"

@dataclass
class OperationCard:
    operation: MillState   # paper: one of +, -, *, /
    repeat: int = 1        # paper: backing mechanism allows a card to repeat n times (Note C)

@dataclass
class VariableCard:
    """Directs movement of values between Store and Mill."""
    source_index: Optional[int]   # paper: Supplying Variable-card — column to read
    dest_index: Optional[int]     # paper: Receiving Variable-card — column to write
    zero_source: bool = False     # paper: Zero Supply-card vs Retaining Supply-card (Note D)

# ── Jacquard-loom Analogy ─────────────────────────────────────────────────────
# Punched cards from the Jacquard loom control which warp threads are raised.
# Lovelace: "the Analytical Engine *weaves algebraical patterns* just as the
# Jacquard-loom weaves flowers and leaves."                          (Note A)
# Operation cards → which operation; Variable cards → which columns.

@dataclass
class CardDeck:
    """Sequence of operation and variable cards — paper: 'the cards'."""
    operation_cards: list[OperationCard] = field(default_factory=list)
    variable_cards:  list[VariableCard]  = field(default_factory=list)

# ── Backing: Card Reuse (Loop Mechanism) ─────────────────────────────────────
# "Backing" reverses the card drum so a card or group of cards is reused.
# paper: "any particular card or set of cards … brought back to the position it
#         occupied just before it was used the preceding time"       (Note C)
# This is a primitive loop mechanism enabling repetition without multiplying cards.

def backed_deck(card: OperationCard, times: int) -> list[OperationCard]:
    # Simulates the backing mechanism: one card logically repeated `times` times.
    # paper: "it is sufficient to employ one single operation-card" for b^n   (Menabrea)
    return [OperationCard(card.operation, repeat=1)] * times

# ── Difference Engine vs Analytical Engine ───────────────────────────────────
# Difference Engine: computes polynomial tables using repeated addition only.
# Analytical Engine: all four operations, Jacquard-controlled; fully general.
# paper: "the Difference Engine can… do nothing but add"            (Note A, Lovelace)
# Lovelace's key insight: operation and variable concerns are *independent*.

@dataclass
class DifferenceEngine:
    """Illustrates the limited predecessor — paper: 7 columns, + only."""
    n_columns: int = 7   # paper: "it consists of seven columns of discs"
    columns: list[int]   = field(default_factory=lambda: [0] * 7)

    def step(self) -> int:
        # paper: each column adds its value to the next column's running total
        for i in range(self.n_columns - 1):
            self.columns[i + 1] += self.columns[i]
        return self.columns[-1]

# ── Sign Arithmetic ───────────────────────────────────────────────────────────
# Signs are combined by adding or subtracting sign-disc digits:
#   even+even or odd+odd → even → positive
#   even+odd or odd+even → odd  → negative          (Menabrea, "The machine is not
# only capable…")                                                    (Menabrea, §signs)

def combine_signs_multiplication(sign_a: int, sign_b: int) -> int:
    # paper: "if the digits of the signs are both even, or both odd, their sum is even"
    # Encode +1 as 0 (even), -1 as 1 (odd).
    a_disc = 0 if sign_a > 0 else 1
    b_disc = 0 if sign_b > 0 else 1
    result_disc = (a_disc + b_disc) % 2   # even=positive, odd=negative
    return 1 if result_disc == 0 else -1

# ── Numbers of Bernoulli — Note G ────────────────────────────────────────────
# Lovelace's Note G describes computing Bernoulli numbers as a worked example
# of a complete program for the Analytical Engine.
# paper: "cards of numbers" — special cards that supply constants like π and
#         Bernoulli numbers directly into the mill.                  (Menabrea)
# (Not modelled in detail: the full operation table is a large numerical example.)

@dataclass
class NumberCard:
    """paper: 'cards of numbers' — supplies a pre-computed constant to the mill."""
    name: str     # paper: e.g. "π", "B₂", "B₄"
    value: float  # the constant's numeric value

BERNOULLI_CARDS = [
    NumberCard("B2",  1/6),
    NumberCard("B4", -1/30),
    NumberCard("B6",  1/42),
]

# ── Conditional Branching ─────────────────────────────────────────────────────
# When a calculation passes through zero or infinity, the engine rings a bell
# and stops, or (if foreseen) automatically switches to a contingent card set.
# paper: "the machine, instead of ringing, will so dispose itself as to present
#         the new cards which have relation to the operation that is to succeed
#         the passage through zero and infinity"                     (Menabrea)

@dataclass
class ConditionalCardSwitch:
    """Primitive conditional branch — triggered by passage through zero/infinity."""
    condition: str        # paper: "cos of n = 1/0" — the condition detected
    normal_cards: CardDeck
    contingent_cards: CardDeck   # paper: "contingently" activated cards

    def select_deck(self, condition_met: bool) -> CardDeck:
        return self.contingent_cards if condition_met else self.normal_cards

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_store_variable_write_read() -> None:
    # Illustrates the Store/Variable column described in Note B.
    store = Store()
    v0 = store.get(0)
    v0.write(1345)
    assert v0.read() == 1345
    assert v0.update_count == 1

def test_example_mill_four_operations() -> None:
    # Illustrates Menabrea's core claim: four operations are sufficient.
    mill = Mill()
    for op, a, b, expected in [
        (MillState.ADDING,       12,  5,  17),
        (MillState.SUBTRACTING,  12,  5,   7),
        (MillState.MULTIPLYING,  12,  5,  60),
        (MillState.DIVIDING,     12,  4,   3),
    ]:
        mill.set_state(op)
        mill.receive(a, b)
        assert mill.execute() == expected

def test_example_difference_engine_squares() -> None:
    # Illustrates the Difference Engine computing perfect squares by repeated addition.
    # Initial state: columns = [2, 5, 9, 0, 0, 0, 0]   (Menabrea, §DiffEngine)
    eng = DifferenceEngine(n_columns=3, columns=[2, 5, 9])
    # After one step: column 1 += col 0 → 7; column 2 += col 1 → 16
    eng.step()
    assert eng.columns[1] == 7   # first difference advances: 5+2 = 7
    assert eng.columns[2] == 16  # next square: 9+7 = 16

def test_example_sign_arithmetic() -> None:
    # Illustrates sign combination for multiplication (Menabrea, §signs).
    assert combine_signs_multiplication(+1, +1) == +1
    assert combine_signs_multiplication(-1, -1) == +1
    assert combine_signs_multiplication(+1, -1) == -1

def test_example_variable_upper_index_tracking() -> None:
    # Illustrates Lovelace's upper index notation (Note D).
    # ^0 V_n = zero; ^1 V_n = first value placed; ^m V_n after m assignments.
    store = Store()
    v = store.get(5)
    assert v.update_count == 0    # paper: ^0 V_5 — column holds zero
    v.write(42)
    assert v.update_count == 1    # paper: ^1 V_5
    v.write(99)
    assert v.update_count == 2    # paper: ^2 V_5
    v.zero()
    assert v.update_count == 0    # paper: column returns to ^0 V_5

def test_example_backing_mechanism() -> None:
    # Illustrates Note C: a single card backed n times produces n repetitions.
    mult_card = OperationCard(MillState.MULTIPLYING)
    deck = backed_deck(mult_card, 6)
    assert len(deck) == 6                               # b^7 requires 6 multiplications
    assert all(c.operation == MillState.MULTIPLYING for c in deck)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Bernoulli number computation (Note G) — large operation table; mathematical, not a new data structure
# uncovered: full two-equation solver operation table (Note D) — numerical example; redundant with mill/store model above
# uncovered: symbolic result computation alongside numerical (Note A) — speculative extension; not implemented in the engine
# uncovered: imaginary quantity handling — Lovelace's conjecture; not formalised in the paper
# uncovered: mechanical details of the carry / overflow mechanism — hardware detail beyond algorithmic model
