"""
Dennis and Misunas (1975) — "A Preliminary Architecture for a Basic Data-Flow Processor"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar


class GatingCode(Enum):
    """Values for the gating code fields g1, g2 in an Instruction Cell (Fig. 10)."""
    NO   = "no"     # operand is not gated
    TRUE = "true"   # accept data on arrival of a true gate packet; discard on false
    FALSE = "false" # accept data on arrival of a false gate packet; discard on true
    CONS = "cons"   # operand is a constant value


class ValueFlag(Enum):
    OFF = "off"
    ON  = "on"


class GateFlag(Enum):
    OFF   = "off"
    TRUE  = "true"
    FALSE = "false"


@dataclass
class Receiver:
    """
    Data or Boolean operand register inside an Instruction Cell (Fig. 11).

    value_flag: OFF = no value received; ON = value received.
    gate_flag:  OFF = no gate-type control packet received;
                TRUE/FALSE = a true/false gate-type control packet arrived.
    gating_code: determines which gate packets are accepted vs discarded.
    value: the payload when value_flag is ON.
    """
    gating_code: GatingCode = GatingCode.NO
    value_flag:  ValueFlag  = ValueFlag.OFF
    gate_flag:   GateFlag   = GateFlag.OFF
    value:       object     = None

    def is_enabled(self) -> bool:
        """
        A receiver is enabled (ready) when its value has arrived AND its gate
        condition is satisfied (Fig. 12, state-transition diagram).
        """
        if self.gating_code == GatingCode.NO:
            return self.value_flag == ValueFlag.ON
        if self.gating_code == GatingCode.CONS:
            return True   # constant — always ready
        if self.gating_code == GatingCode.TRUE:
            return self.value_flag == ValueFlag.ON and self.gate_flag == GateFlag.TRUE
        if self.gating_code == GatingCode.FALSE:
            return self.value_flag == ValueFlag.ON and self.gate_flag == GateFlag.FALSE
        return False

    def reset(self) -> None:
        """Receivers reset to their initial state after a Cell fires (Fig. 12)."""
        self.value_flag = ValueFlag.OFF
        self.gate_flag  = GateFlag.OFF
        self.value      = None


# ---------------------------------------------------------------------------
# Instruction Cell
# ---------------------------------------------------------------------------

@dataclass
class InstructionCell:
    """
    One Instruction Cell in Memory — maps to one operator/decider in the
    data-flow graph (Figs. 3, 10).

    instruction: operation code (e.g. '+', '<', 'ident').
    destinations: list of Memory register addresses that receive result packets.
    receivers: operand registers (1 or 2) holding incoming data values.
    """
    instruction:  str
    destinations: list[int]
    receivers:    list[Receiver] = field(default_factory=list)

    def is_enabled(self) -> bool:
        """
        A Cell fires when the instruction register is set (always true) AND
        all operand registers are enabled (Fig. 12, §"Instruction Cell Operation").
        """
        return all(r.is_enabled() for r in self.receivers)

    def fire(self) -> tuple[object, ...]:
        """
        Remove operand tokens, compute, produce result tokens for each
        destination.  Resets receivers so the Cell can accept new tokens.
        Actual arithmetic is stubbed; the token-flow semantics are the point.
        """
        operands = tuple(r.value for r in self.receivers)
        for r in self.receivers:
            r.reset()
        # Stub: return operands as the "result" — a real unit would execute
        # the instruction code and route the result to self.destinations.
        return operands


# ---------------------------------------------------------------------------
# Packet types
# ---------------------------------------------------------------------------

@dataclass
class DataPacket:
    """Carries a computed value to a destination register (§"Elementary Processor")."""
    destination: int   # register address in Memory
    value:       object


@dataclass
class ControlPacket:
    """
    Gate-type or value-type control packet produced by a Decision Unit
    (§"Decision Capability").

    tag: 'gate' means this packet gates an operand register;
         'value' means it provides a Boolean operand.
    truth_value: True / False carried by the packet.
    destination: register address.
    """
    destination: int
    truth_value: bool
    tag: str = "gate"   # 'gate' | 'value'


# ---------------------------------------------------------------------------
# Two-level memory: Association Table & Cell Block
# ---------------------------------------------------------------------------

class CellStatus(Enum):
    FREE     = "free"
    ENGAGED  = "engaged"   # packet arrived; waiting for instruction from aux memory
    OCCUPIED = "occupied"  # instruction loaded; receiving operands


@dataclass
class AssociationEntry:
    """One row of the Association Table inside a Cell Block (§"Cell Block Operation")."""
    minor_address: int | None
    status:        CellStatus


@dataclass
class CellBlock:
    """
    A group of Instruction Cells sharing a major address — implements the
    cache layer of the two-level memory (Fig. 15, §"Two-Level Memory Hierarchy").

    major_address: high-order bits shared by all instructions in this block.
    cells:         the physical Instruction Cells (cache slots).
    table:         Association Table mapping minor address → (cell index, status).
    stack:         LRU ordering of occupied cells for displacement candidates.
    """
    major_address: int
    cells:         list[InstructionCell]
    table:         list[AssociationEntry] = field(default_factory=list)
    stack:         list[int] = field(default_factory=list)   # cell indices, LRU order

    def _find_cell_by_minor(self, minor: int) -> int | None:
        """Return cell index if minor address is already in the Association Table."""
        for i, entry in enumerate(self.table):
            if entry.minor_address == minor:
                return i
        return None

    def _evict(self) -> int:
        """
        Choose the least-recently-used occupied cell for displacement (§"Procedure 1,
        step 3").  Returns the cell index.
        """
        for idx in self.stack:
            if self.table[idx].status == CellStatus.OCCUPIED:
                return idx
        raise RuntimeError("no occupied cell available for eviction")

    def receive_data_packet(self, minor: int, value: object) -> str:
        """
        Procedure 1: arrival of a data or control packet (minor address n, content y).
        Returns a symbolic action: 'request_instruction', 'update_receiver', or 'fire'.
        """
        cell_idx = self._find_cell_by_minor(minor)

        if cell_idx is None:
            # step 2 / step 3: must assign a cell
            free_cells = [i for i, e in enumerate(self.table)
                          if e.status == CellStatus.FREE]
            if free_cells:
                cell_idx = free_cells[0]
                self.table[cell_idx] = AssociationEntry(minor, CellStatus.FREE)
            else:
                cell_idx = self._evict()
                # step 3: evict — send instruction packet to Instruction Memory
                self.table[cell_idx] = AssociationEntry(minor, CellStatus.FREE)
            # step 4: mark ENGAGED and request instruction from aux memory
            self.table[cell_idx].status = CellStatus.ENGAGED
            return "request_instruction"

        # step 5: update operand receiver in the cell
        # (actual receiver update omitted — depends on instruction semantics)
        cell = self.cells[cell_idx]
        if self.table[cell_idx].status == CellStatus.OCCUPIED and cell.is_enabled():
            # step 6: cell is enabled → fire
            self.stack = [i for i in self.stack if i != cell_idx] + [cell_idx]
            return "fire"
        return "update_receiver"

    def receive_instruction_packet(self, minor: int,
                                   instruction: InstructionCell) -> None:
        """
        Procedure 2: arrival of an instruction packet from Instruction Memory.
        Transitions the cell from ENGAGED to OCCUPIED (§"Procedure 2").
        """
        cell_idx = self._find_cell_by_minor(minor)
        if cell_idx is None:
            raise ValueError(f"no ENGAGED cell for minor address {minor}")
        self.cells[cell_idx] = instruction
        self.table[cell_idx].status = CellStatus.OCCUPIED
        # Add to displacement stack
        if cell_idx not in self.stack:
            self.stack.append(cell_idx)


# ---------------------------------------------------------------------------
# Basic data-flow language: actors for conditionals and iteration
# ---------------------------------------------------------------------------

class ActorKind(Enum):
    """Types of actors in the basic data-flow language (Fig. 7)."""
    OPERATOR  = "operator"   # arithmetic / logical
    DECIDER   = "decider"    # produces a control token (true/false)
    TGATE     = "T-gate"     # passes data token when control is true
    FGATE     = "F-gate"     # passes data token when control is false
    MERGE     = "merge"      # selects one of two data inputs based on control
    BOOL_OP   = "boolean"    # AND / OR on control tokens
    LINK_DATA = "data-link"  # copies value to multiple destinations
    LINK_CTRL = "ctrl-link"  # propagates a control token


@dataclass
class Actor:
    """
    A node in a basic data-flow program graph (§"The Basic Data-Flow Language").

    kind:    what this actor does.
    inputs:  symbolic port names expected (data and/or control).
    outputs: symbolic destination addresses for result tokens.
    """
    kind:    ActorKind
    inputs:  list[str]
    outputs: list[str]
    __test__: ClassVar[bool] = False   # not a pytest class


def tgate_fire(data_token: object, control: bool) -> object | None:
    """
    T-gate: pass data_token to output if control is True; absorb otherwise (Fig. 7c).
    Returns the token that should be placed on the output arc, or None if absorbed.
    """
    return data_token if control else None


def fgate_fire(data_token: object, control: bool) -> object | None:
    """
    F-gate: pass data_token to output if control is False; absorb otherwise (Fig. 7d).
    """
    return None if control else data_token


def merge_fire(true_input: object, false_input: object, control: bool) -> object:
    """
    Merge actor: select the input corresponding to control (Fig. 7e).
    The un-selected arc is not affected.
    """
    return true_input if control else false_input


# ---------------------------------------------------------------------------
# Example: elementary sum computation y := (a+b)/x , x := (a*(a+b))+b
# (Fig. 1 of the paper)
# ---------------------------------------------------------------------------

def test_example_elementary_program() -> None:
    """Trace the token firing order for the simple program in Figure 1."""
    # Tokens carry values; firing is data-driven.
    a, b, x_init = 3, 4, 5

    a_plus_b   = a + b              # A1 fires when a and b tokens arrive
    y_result   = a_plus_b / x_init  # A2 fires after A1
    x_result   = (a * a_plus_b) + b # A3, A4 fire concurrently with A2

    assert y_result == 7 / 5
    assert x_result == (3 * 7) + 4


def test_example_gating_codes() -> None:
    """Receiver gating: a true-gated receiver accepts data only on a true gate packet."""
    r = Receiver(gating_code=GatingCode.TRUE)
    assert not r.is_enabled()       # no data, no gate

    r.value_flag = ValueFlag.ON
    r.value = 42
    assert not r.is_enabled()       # data arrived but gate not yet received

    r.gate_flag = GateFlag.TRUE
    assert r.is_enabled()           # both data and matching gate present

    r.gate_flag = GateFlag.FALSE    # wrong gate polarity — data is discarded
    assert not r.is_enabled()


def test_example_tgate_fgate_merge() -> None:
    """Conditional actors steer data tokens based on a control token."""
    assert tgate_fire(99, True)  == 99
    assert tgate_fire(99, False) is None

    assert fgate_fire(99, False) == 99
    assert fgate_fire(99, True)  is None

    assert merge_fire("yes_branch", "no_branch", True)  == "yes_branch"
    assert merge_fire("yes_branch", "no_branch", False) == "no_branch"


def test_example_cell_block_procedure() -> None:
    """
    Simulate the two-level memory cache: a data packet arrives for an instruction
    not yet loaded into any cell — the cell block requests the instruction.
    """
    # Build a small cell block with two free cells.
    cells = [
        InstructionCell(instruction="plus", destinations=[10], receivers=[Receiver(), Receiver()]),
        InstructionCell(instruction="ident", destinations=[11], receivers=[Receiver()]),
    ]
    table = [
        AssociationEntry(minor_address=None, status=CellStatus.FREE),
        AssociationEntry(minor_address=None, status=CellStatus.FREE),
    ]
    block = CellBlock(major_address=0, cells=cells, table=table)

    # Packet arrives for minor address 5 — no cell is yet engaged for it.
    action = block.receive_data_packet(minor=5, value=17)
    assert action == "request_instruction"    # block must fetch from aux memory
    assert block.table[0].status == CellStatus.ENGAGED


# uncovered: arbitration network round-robin scheduling — hardware routing detail; code adds no insight
# uncovered: distribution network routing — mirror of arbitration; same reason
# uncovered: pipelined operation units — implementation detail, not the paper's conceptual contribution
# uncovered: speed-independent asynchronous circuit designs (reference [7]) — out of scope
# uncovered: formal state-transition diagram for all gating code / receiver combinations — prose table; enumerated above sufficiently
