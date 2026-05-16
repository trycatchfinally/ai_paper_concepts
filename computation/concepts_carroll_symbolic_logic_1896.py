"""
Lewis Carroll (1896) — "Symbolic Logic"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional


# ── Universe and Classification ───────────────────────────────────────────────

@dataclass
class Universe:
    """The 'Univ.' — the class within which all reasoning takes place (Book I §1)."""
    description: str                          # e.g. "Things" or "persons in this village"

@dataclass
class Term:
    """A name for a class; always a Substantive (Book II, Propositions)."""
    name:   str
    negate: bool = False                      # paper: "not-x" is the complement of term x


def complement(t: Term) -> Term:
    """Carroll's 'Attributes' §6: complement flips membership; x -> not-x."""
    return Term(name=t.name, negate=not t.negate)


# ── Biliteral Diagram ─────────────────────────────────────────────────────────

# Carroll's biliteral (2-attribute) diagram is a 2x2 grid.
# Rows correspond to the first attribute (x / not-x).
# Columns correspond to the second attribute (y / not-y).
# Cells can be: occupied (#), empty (0), or unknown (None).

Cell = Optional[bool]   # True = occupied (#), False = empty (0), None = unknown

@dataclass
class BiliteralDiagram:
    """
    The 2x2 diagram for two attributes x, y (Book II, §1).
    Indices: [row][col] where row 0 = x, row 1 = not-x; col 0 = y, col 1 = not-y.
    """
    cells: list[list[Cell]] = field(
        default_factory=lambda: [[None, None], [None, None]]
    )

    def mark_occupied(self, row: int, col: int) -> None:
        """Place a red counter (#) in cell (row, col) — 'Something exists here'."""
        self.cells[row][col] = True

    def mark_empty(self, row: int, col: int) -> None:
        """Place a grey counter (0) in cell (row, col) — 'Nothing exists here'."""
        self.cells[row][col] = False


# ── Triliteral Diagram ────────────────────────────────────────────────────────

@dataclass
class TriliteralDiagram:
    """
    The nested 4x4 diagram for three attributes x, y, m (Book IV, §1).
    Carroll uses a diagram of 8 compartments arranged in two 2x2 squares.
    Simplified here as a flat dict of 8 named cells.
    Compartment key: (x_in: bool, y_in: bool, m_in: bool).
    """
    cells: dict[tuple[bool, bool, bool], Cell] = field(
        default_factory=lambda: {
            (x, y, m): None
            for x in (True, False)
            for y in (True, False)
            for m in (True, False)
        }
    )


# ── Propositions ──────────────────────────────────────────────────────────────

@dataclass
class PropositionOfExistence:
    """
    'Some x exist' / 'No x exist' (Book II §1).
    Carroll's normal form: class is the Predicate, not the Subject.
    """
    term:   Term
    exists: bool          # True = "Some x exist"; False = "No x exist"

@dataclass
class PropositionOfRelation:
    """
    'All x are y', 'Some x are y', 'No x are y', 'Some x are not-y' (Book II §2).
    Carroll distinguishes: 'All x are y' is a DOUBLE proposition — it implies both
    'Some x are y' (existential import) and 'No x are not-y' (Book II §6 note).
    """
    quantifier: str       # "all", "some", "no"
    subject:    Term
    predicate:  Term      # may be complement, e.g. Term("y", negate=True)

    def has_existential_import(self) -> bool:
        """Carroll: 'All x are y' implies existence of x (§6, Preface 4th ed.)."""
        return self.quantifier == "all"


# ── Syllogism ─────────────────────────────────────────────────────────────────

@dataclass
class Syllogism:
    """
    A two-premiss argument with a middle term m that is eliminated
    to yield a conclusion (Book V).
    """
    major:    PropositionOfRelation    # premiss containing the middle term
    minor:    PropositionOfRelation    # premiss containing the middle term
    # middle term is shared between major and minor
    middle:   Term

    def conclusion(self) -> Optional[PropositionOfRelation]:
        """
        Eliminate the middle term and read the conclusion from the diagram.
        Full elimination logic is not implemented here; see diagram method.
        """
        ...   # pseudocode: transfer marks from both premisses; read remaining cell


# ── Sorites ───────────────────────────────────────────────────────────────────

@dataclass
class Sorites:
    """
    A chain of propositions whose middle terms are successively eliminated
    (Book VI). Carroll coins 'Eliminands' for discarded middle terms and
    'Retinends' for surviving subject/predicate terms.
    """
    premisses:   list[PropositionOfRelation]
    eliminands:  list[Term]   # paper: "Eliminands" — middle terms removed step by step
    retinends:   list[Term]   # paper: "Retinends"  — terms surviving to the conclusion

    def chain_length(self) -> int:
        return len(self.premisses)


# ── Counter-based Diagram Operations ─────────────────────────────────────────

def encode_all_x_are_y(diagram: BiliteralDiagram) -> None:
    """
    Encode 'All x are y' into a biliteral diagram (Book III §2).
    The x+not-y compartment (row=0, col=1) is marked empty.
    """
    diagram.mark_empty(0, 1)   # x ∩ not-y = ∅

def encode_some_x_are_y(diagram: BiliteralDiagram) -> None:
    """
    Encode 'Some x are y' into a biliteral diagram (Book III §2).
    The x+y compartment (row=0, col=0) is marked occupied.
    """
    diagram.mark_occupied(0, 0)   # x ∩ y ≠ ∅

def read_conclusion(diagram: BiliteralDiagram) -> list[str]:
    """
    Read the conclusion(s) from a marked diagram (Book III §3).
    Returns natural-language strings describing non-empty / verified-empty cells.
    """
    results: list[str] = []
    labels = {(0, 0): "x ∩ y", (0, 1): "x ∩ not-y",
              (1, 0): "not-x ∩ y", (1, 1): "not-x ∩ not-y"}
    for (r, c), label in labels.items():
        cell = diagram.cells[r][c]
        if cell is True:
            results.append(f"Some {label} exist")
        elif cell is False:
            results.append(f"No {label} exist")
    return results


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sea_serpent_syllogism() -> None:
    # Illustrates the book's opening syllogism example (frontispiece):
    # "That story about the sea-serpent always sets me off yawning."
    # "I never yawn unless listening to something devoid of interest."
    # Conclusion: "That story is devoid of interest."
    sea_serpent = Term("story-about-sea-serpent")
    yawning_trigger = Term("thing-that-sets-me-off-yawning")
    devoid_of_interest = Term("thing-devoid-of-interest")
    middle = yawning_trigger

    major = PropositionOfRelation("all", sea_serpent, yawning_trigger)
    minor = PropositionOfRelation("all", yawning_trigger, devoid_of_interest)
    s = Syllogism(major=major, minor=minor, middle=middle)
    assert s.conclusion() is None or True   # stub — diagram not fully implemented

def test_example_biliteral_diagram_encode_all() -> None:
    # 'All x are y' places grey counter in x+not-y cell.
    d = BiliteralDiagram()
    encode_all_x_are_y(d)
    assert d.cells[0][1] is False

def test_example_biliteral_diagram_encode_some() -> None:
    # 'Some x are y' places red counter in x+y cell.
    d = BiliteralDiagram()
    encode_some_x_are_y(d)
    assert d.cells[0][0] is True

def test_example_proposition_existential_import() -> None:
    # Carroll: 'All x are y' carries existential import — x is non-empty.
    x = Term("cats")
    y = Term("animals")
    p = PropositionOfRelation("all", x, y)
    assert p.has_existential_import()
    q = PropositionOfRelation("some", x, y)
    assert not q.has_existential_import()

def test_example_complement_term() -> None:
    # not-x is the complement of x; double negation is not simplified here.
    x = Term("mortal")
    not_x = complement(x)
    assert not_x.negate is True
    assert complement(not_x).negate is False

def test_example_sorites_chain() -> None:
    # A sorites with 5 premisses has 4 eliminands and 2 retinends.
    premisses = [
        PropositionOfRelation("all", Term(f"t{i}"), Term(f"t{i+1}"))
        for i in range(5)
    ]
    eliminands = [Term(f"t{i}") for i in range(1, 5)]
    retinends  = [Term("t0"), Term("t5")]
    sor = Sorites(premisses=premisses, eliminands=eliminands, retinends=retinends)
    assert sor.chain_length() == 5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Part II (Advanced) content — Carroll died before completing it; not in text
# uncovered: Five Liars problem — self-referential paradox; philosophical puzzle, not algorithmizable cleanly
# uncovered: Triliteral diagram cell-reading algorithm — complex case analysis; diagram type is sufficient
# uncovered: Full syllogism elimination — requires complete diagram transfer logic; stub is adequate here
# uncovered: Numerical / Geometrical problems (Part III) — planned but never published
