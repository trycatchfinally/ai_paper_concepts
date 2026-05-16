"""
Gardner (1970) — "Mathematical Games: The Fantastic Combinations of John Conway's New Solitaire Game 'Life'"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Iterator

# ── Grid and Cell Model ────────────────────────────────────────────────────────

# paper: "counter" — a live cell occupying one cell of the (infinite) checkerboard
Cell = tuple[int, int]   # (row, col) coordinates; integer plane assumed infinite

@dataclass
class Grid:
    """Sparse representation of live cells; dead cells are absent from the set."""
    live: set[Cell] = field(default_factory=set)

    def is_alive(self, cell: Cell) -> bool:
        return cell in self.live

    def neighbor_coords(self, cell: Cell) -> list[Cell]:
        """All 8 Moore-neighborhood cells (4 orthogonal + 4 diagonal)."""
        r, c = cell
        return [
            (r-1, c-1), (r-1, c), (r-1, c+1),
            (r,   c-1),            (r,   c+1),
            (r+1, c-1), (r+1, c), (r+1, c+1),
        ]

    def neighbor_count(self, cell: Cell) -> int:
        """Count live neighbors; used by all three genetic laws."""
        return sum(1 for n in self.neighbor_coords(cell) if n in self.live)

    def candidate_cells(self) -> set[Cell]:
        """
        Cells that could change state in the next generation:
        every live cell and every dead cell adjacent to at least one live cell.
        paper: "all births and deaths occur simultaneously" — so we must collect
        all candidates before applying any rules.
        """
        candidates: set[Cell] = set()
        for cell in self.live:
            candidates.add(cell)
            candidates.update(self.neighbor_coords(cell))
        return candidates


# ── Conway's Genetic Laws ──────────────────────────────────────────────────────

def next_generation(grid: Grid) -> Grid:
    """
    Apply Conway's three genetic laws simultaneously to produce the next generation.

    Rule 1 — Survival: a live cell with 2 or 3 live neighbors survives.
    Rule 2 — Death:
        - overcrowding: a live cell with 4+ neighbors dies.
        - isolation:    a live cell with 0 or 1 neighbors dies.
    Rule 3 — Birth: a dead cell with exactly 3 live neighbors becomes alive.

    paper: "It is important to understand that all births and deaths occur
    simultaneously. Together they constitute a single generation." (p. 120)
    """
    new_live: set[Cell] = set()
    for cell in grid.candidate_cells():
        n = grid.neighbor_count(cell)
        alive = grid.is_alive(cell)
        if alive and n in (2, 3):       # Rule 1: survival
            new_live.add(cell)
        elif not alive and n == 3:      # Rule 3: birth
            new_live.add(cell)
        # else: Rule 2 death (omission = death)
    return Grid(live=new_live)


def evolve(grid: Grid, generations: int) -> Iterator[Grid]:
    """Yield successive generations; paper calls each step a 'move'."""
    current = grid
    for _ in range(generations):
        current = next_generation(current)
        yield current


# ── Named Configurations ───────────────────────────────────────────────────────

class Configs:
    """
    Factory for named still-lifes, oscillators, and spaceships described in the paper.
    paper coordinate convention: row increases downward, col rightward.
    """

    @staticmethod
    def block() -> Grid:
        """paper: 'block' — 2×2 square; simplest still-life (stable)."""
        return Grid(live={(0,0),(0,1),(1,0),(1,1)})

    @staticmethod
    def blinker() -> Grid:
        """paper: 'blinker' — three-cell row; period-2 oscillator ('flip-flop')."""
        return Grid(live={(0,0),(0,1),(0,2)})

    @staticmethod
    def glider() -> Grid:
        """
        paper: 'featherweight spaceship' — five-cell pattern that translates
        diagonally one cell every four generations (speed c/4).
        Conway: "the maximum speed diagonally is a fourth the speed of light."
        """
        return Grid(live={(0,1),(1,2),(2,0),(2,1),(2,2)})

    @staticmethod
    def r_pentomino() -> Grid:
        """
        paper: 'R pentomino' — the only pentomino without a quick fate;
        tracked for 460 moves, emits gliders, fate unknown at time of writing.
        """
        return Grid(live={(0,1),(0,2),(1,0),(1,1),(2,1)})

    @staticmethod
    def beehive() -> Grid:
        """paper: 'beehive' — 6-cell still-life; frequently produced pattern."""
        return Grid(live={(0,1),(0,2),(1,0),(1,3),(2,1),(2,2)})


# ── Outcome Classification ─────────────────────────────────────────────────────

class Outcome:
    """
    Three terminal outcomes described by Conway's three desiderata for rule design.
    paper: "fading away completely … settling into a stable configuration …
    entering an oscillating phase" (p. 121)
    """
    STABLE    = "stable"       # 'still life' — no further change
    OSCILLATE = "oscillating"  # repeats a cycle of two or more periods
    EXTINCT   = "extinct"      # all counters vanish


def classify_outcome(grid: Grid, max_gen: int = 1000) -> str:
    """
    Heuristic classifier; not a proof.
    paper describes all three outcomes as equally valid fates for initial patterns.
    """
    history: list[frozenset[Cell]] = []
    current = grid
    for _ in range(max_gen):
        fs = frozenset(current.live)
        if fs in history:
            if len(fs) == 0:
                return Outcome.EXTINCT
            return Outcome.OSCILLATE
        history.append(fs)
        nxt = next_generation(current)
        if frozenset(nxt.live) == fs:
            return Outcome.STABLE
        current = nxt
    return Outcome.OSCILLATE   # assumed oscillating if not resolved


# ── Speed of Light ─────────────────────────────────────────────────────────────

# paper: "the speed a chess king moves in any direction … the 'speed of light'"
# Maximum propagation speed = 1 cell per generation in any direction.
# Glider speed: 1 cell diagonally per 4 generations → c/4.
# Orthogonal spaceships (heavier): at most c/2.
SPEED_OF_LIGHT: int = 1   # cells per generation; upper bound on propagation
GLIDER_SPEED_NUMERATOR:   int = 1
GLIDER_SPEED_DENOMINATOR: int = 4   # c/4 diagonal


# ── Conway's Population-Growth Conjecture ─────────────────────────────────────

# paper: "Conway conjectures that no pattern can grow without limit."
# Disproof strategies: a 'gun' (shoots gliders repeatedly) or a 'puffer train'.
# Conway offered $50 prize; the Gosper glider gun was discovered shortly after.

# uncovered here because the gun requires a 46-cell pattern and is better
# observed than coded as a static initialiser.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_block_is_stable() -> None:
    # block survives unchanged for one generation → still life
    block = Configs.block()
    nxt = next_generation(block)
    assert nxt.live == block.live

def test_example_blinker_oscillates() -> None:
    # blinker alternates between horizontal and vertical — period 2
    horiz = Configs.blinker()
    gen1 = next_generation(horiz)
    gen2 = next_generation(gen1)
    assert frozenset(gen2.live) == frozenset(horiz.live)

def test_example_glider_translates() -> None:
    # glider returns to same shape (different position) after 4 generations
    g0 = Configs.glider()
    g4 = g0
    for _ in range(4):
        g4 = next_generation(g4)
    # shape is same; position offset by (-1, +1) diagonally
    min_r0 = min(r for r, _ in g0.live)
    min_c0 = min(c for _, c in g0.live)
    min_r4 = min(r for r, _ in g4.live)
    min_c4 = min(c for _, c in g4.live)
    assert (min_r4 - min_r0, min_c4 - min_c0) == (1, 1)   # diagonal translation

def test_example_lone_cell_dies() -> None:
    # single organism vanishes on first move (isolation death)
    g = Grid(live={(0,0)})
    assert next_generation(g).live == set()

def test_example_classify_block() -> None:
    # classifier correctly identifies block as stable
    assert classify_outcome(Configs.block()) == Outcome.STABLE

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Gosper glider gun — 46-cell pattern; better observed dynamically than coded as static data
# uncovered: puffer train — requires large search space; not described structurally in paper
# uncovered: n-counter row life histories (n=1..20) — tabular data, no algorithmic insight to model
# uncovered: pulsar CP 48-56-72 — oscillator with period 3; shape is descriptive not structural
# uncovered: population-growth proof/disproof — mathematical existence argument, code adds no insight
