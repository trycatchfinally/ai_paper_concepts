"""
Newell & Simon (1976) — "Computer science as empirical inquiry: Symbols and search"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Physical Symbol System (PSS) ─────────────────────────────────────────────
# First law of qualitative structure (§ "Physical symbol systems"):
#   "A physical symbol system has the necessary and sufficient means for
#    general intelligent action."
# Components: symbols, symbol structures, processes, interpreter, memory, i/o.

Symbol = str  # paper: atomic pattern; meaningless unless interpreted

@dataclass
class SymbolStructure:
    """A composite of symbols arranged in relation to each other (§ PSS)."""
    label:    str              # paper: the 'token' at a node
    children: list[SymbolStructure] = field(default_factory=list)
    # Designation: a symbol can point to a structure elsewhere in memory
    designates: str | None = None  # paper: "the symbol designates that structure"


@dataclass
class Memory:
    """Modifiable store of symbol structures (§ PSS)."""
    store: dict[str, SymbolStructure] = field(default_factory=dict)

    def read(self, address: str) -> SymbolStructure | None:
        return self.store.get(address)

    def write(self, address: str, structure: SymbolStructure) -> None:
        self.store[address] = structure


@dataclass
class PhysicalSymbolSystem:
    """
    Minimal realization of the PSS laws (§ PSS hypothesis).
    A PSS can interpret symbol structures as programs (stored-program principle).
    """
    memory:   Memory
    processes: list[Callable[[Memory], None]] = field(default_factory=list)

    def interpret(self, program_address: str) -> None:
        """Run a symbol structure stored at program_address as a process."""
        # paper: "an interpreter that, when given a program, can execute it"
        prog = self.memory.read(program_address)
        if prog is None:
            return
        for process in self.processes:
            process(self.memory)          # processes operate on symbol structures


# ── Heuristic Search ──────────────────────────────────────────────────────────
# Second law of qualitative structure (§ "Heuristic search"):
#   "Symbol systems solve problems by generating potential solutions and
#    testing them, that is, by searching."

class NodeStatus(str, Enum):
    OPEN     = "open"      # generated but not yet evaluated
    CLOSED   = "closed"    # evaluated; successors generated
    GOAL     = "goal"      # satisfies the goal test
    FAILED   = "failed"    # pruned or exhausted


@dataclass
class SearchNode:
    """One state in the problem space (§ Heuristic search)."""
    state:    str           # symbolic description of this situation
    parent:   SearchNode | None = None
    cost:     float = 0.0  # path cost from initial state
    status:   NodeStatus = NodeStatus.OPEN


@dataclass
class ProblemSpace:
    """
    Paper's 'problem space': an initial state, goal condition, and operators
    that produce new states. Heuristics guide the search through it.
    """
    initial_state:    str
    goal_test:        Callable[[str], bool]
    operators:        list[Callable[[str], list[str]]]  # state → successor states
    heuristic:        Callable[[str], float]            # estimated cost to goal


def heuristic_search(space: ProblemSpace) -> list[str] | None:
    """
    Generic best-first search (paper: heuristic-guided search, §Heuristic search).
    Returns path from initial to goal, or None if the space is exhausted.
    The heuristic 'extracts information from the problem domain' to prune wrong turns.
    """
    import heapq
    start = SearchNode(space.initial_state)
    open_list: list[tuple[float, SearchNode]] = [(0.0, start)]
    visited: set[str] = set()

    while open_list:
        _, node = heapq.heappop(open_list)
        if node.state in visited:
            continue
        visited.add(node.state)
        if space.goal_test(node.state):
            # reconstruct path
            path: list[str] = []
            cur: SearchNode | None = node
            while cur:
                path.append(cur.state)
                cur = cur.parent
            return list(reversed(path))
        for successor in space.operators[0](node.state):  # apply first operator
            child = SearchNode(successor, parent=node, cost=node.cost + 1.0)
            h = space.heuristic(successor)
            heapq.heappush(open_list, (child.cost + h, child))
    return None


# ── Means-Ends Analysis ───────────────────────────────────────────────────────
# Paper cites GPS (General Problem Solver) as the canonical heuristic technique
# (§ "The General Problem Solver" section of the background text).
# MEA reduces the difference between current state and goal by selecting
# operators that reduce the most important current difference.

@dataclass
class Difference:
    """Symbolic description of how current state departs from goal (paper: MEA)."""
    label:      str    # name of the discrepancy (paper: "the difference")
    importance: int    # rank; paper: differences are ordered by a table of connections

@dataclass
class Operator:
    """An operator is applicable when preconditions match; it reduces differences."""
    name:         str
    preconditions: list[str]           # what must be true before applying
    reduces:       list[str]           # which difference labels this operator reduces

def means_ends_step(
    current: str,
    goal:    str,
    differences: list[Difference],
    operators:   list[Operator],
) -> str | None:
    """
    One MEA step: find the most important difference, pick an operator that
    reduces it, produce a new state. Returns the name of the operator chosen
    or None if no match (paper: GPS §, "Newell & Simon 1972").
    """
    if not differences:
        return None
    top_diff = min(differences, key=lambda d: d.importance)  # highest priority
    for op in operators:
        if top_diff.label in op.reduces:
            return op.name  # paper: "apply the operator that reduces this difference"
    return None


# ── List Processing and Symbolic Representation ───────────────────────────────
# Paper notes that list processing (IPL, LISP) made the denotational capacity
# of symbols concrete and implementation-independent (§ "Background").
# A singly-linked list with symbolic atoms models the IPL cell structure.

@dataclass
class Cell:
    """IPL 'cell': a pair of symbolic addresses (paper: list processing §)."""
    car: str | None = None   # 'address register'  — head of list
    cdr: str | None = None   # 'decrement register' — rest of list or next cell ptr


Memory2 = dict[str, Cell]  # the full IPL memory: address → cell

def cons(memory: Memory2, head: str, tail: str | None, addr: str) -> str:
    """Create a new cell and store it at addr (paper: IPL cons operation)."""
    memory[addr] = Cell(car=head, cdr=tail)
    return addr

def car(memory: Memory2, addr: str) -> str | None:
    """Return the head element of a list cell (paper: CAR operation)."""
    return memory[addr].car if addr in memory else None

def cdr(memory: Memory2, addr: str) -> str | None:
    """Return the tail pointer of a list cell (paper: CDR operation)."""
    return memory[addr].cdr if addr in memory else None


# ── Intelligence as Knowledge-Guided Search ───────────────────────────────────
# Key claim (§ "What Next?" and throughout): intelligence is not magic —
# it is serial search guided by information extracted from the task domain.
# More domain knowledge → less search needed → more 'intelligent' behavior.

@dataclass
class KnowledgeSource:
    """Domain knowledge used to prune or guide search (paper: §heuristic search)."""
    domain:      str              # e.g. "chess", "theorem proving"
    heuristics:  list[str]        # symbolic rules extracted from the domain
    branching_factor_reduction: float  # how much knowledge cuts down search


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_pss_write_and_read() -> None:
    # Illustrates the PSS memory model: symbols written at addresses, read back
    mem = Memory()
    s = SymbolStructure(label="CAT", designates="animal-001")
    mem.write("sym-42", s)
    result = mem.read("sym-42")
    assert result is not None and result.label == "CAT"


def test_example_heuristic_search_path() -> None:
    # Illustrates heuristic-guided search finding a path in a simple space
    space = ProblemSpace(
        initial_state="A",
        goal_test=lambda s: s == "C",
        operators=[lambda s: {"A": ["B", "C"], "B": ["C"], "C": []}.get(s, [])],
        heuristic=lambda s: {"A": 2, "B": 1, "C": 0}.get(s, 99),
    )
    path = heuristic_search(space)
    _ = path  # should be ["A", "C"] (direct route via heuristic)


def test_example_means_ends_analysis() -> None:
    # Illustrates picking an operator that reduces the top-priority difference
    diffs = [Difference("LOCATION", importance=1), Difference("FORM", importance=2)]
    ops = [
        Operator("MOVE", preconditions=["at-A"], reduces=["LOCATION"]),
        Operator("TRANSFORM", preconditions=["at-B"], reduces=["FORM"]),
    ]
    chosen = means_ends_step("state-A", "goal", diffs, ops)
    assert chosen == "MOVE"  # LOCATION is importance=1 (most important)


def test_example_list_processing() -> None:
    # Illustrates IPL-style cons/car/cdr on a symbolic memory (paper §background)
    mem: Memory2 = {}
    cons(mem, "ATOM-X", None, "cell-1")
    cons(mem, "ATOM-Y", "cell-1", "cell-2")
    assert car(mem, "cell-2") == "ATOM-Y"
    assert cdr(mem, "cell-2") == "cell-1"
    assert car(mem, "cell-1") == "ATOM-X"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proof of PSS sufficiency — the claim is an empirical one
#            ("computer science as empirical inquiry"), not a mathematical theorem;
#            no code adds insight here
# uncovered: specific heuristics of GPS (table of connections, goal stack)
#            — the mechanism is well-captured by MEA above; the full GPS table is
#            a data artefact, not a structural concept
# uncovered: human cognitive simulation / verbal protocol analysis — the paper
#            discusses using programs to model human problem solving; that requires
#            psychological data, not a code structure
# uncovered: empirical methodology argument — the paper's philosophical stance
#            on CS as an empirical (not purely formal) science is prose reasoning,
#            not something Python code illuminates
