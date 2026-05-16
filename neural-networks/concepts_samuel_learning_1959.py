"""
Arthur L. Samuel (1959) — "Some Studies in Machine Learning Using the Game of Checkers"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Board Representation ───────────────────────────────────────────────────────
# "Board positions are stored by sets of machine words, four words normally
#  being used to represent any particular board position. Thirty-two bit
#  positions ... are assigned to the 32 playing squares on the checkerboard."
# (§ The basic checker-playing program)

PieceSet = int   # bitmask over 32 squares; paper uses one 36-bit IBM 704 word per piece type

@dataclass
class BoardPosition:
    """
    Compact bitboard representation.
    Paper uses four words: (machine pieces, machine kings, opponent pieces, opponent kings).
    """
    machine_pieces:   PieceSet = 0   # paper: machine's ordinary pieces
    machine_kings:    PieceSet = 0   # paper: machine's kings (weight 3, vs 2 for pieces)
    opponent_pieces:  PieceSet = 0
    opponent_kings:   PieceSet = 0

    def piece_count(self, mask: PieceSet) -> int:
        return bin(mask).count("1")

# ── Scoring Polynomial ─────────────────────────────────────────────────────────
# "The standard method of scoring the resulting board positions has been in
#  terms of a linear polynomial." (§ The basic checker-playing program)
# "Those terms with numerically small coefficients should measure criteria
#  related as intermediate goals to the criteria measured by the larger terms."

@dataclass
class ScoringTerm:
    """One term in the linear evaluation polynomial."""
    name:        str
    coefficient: float   # paper: adjusted during learning; sign is fixed by experimenter
    # Paper notes the piece-ratio sign must be fixed ("it is one of the
    # instructions to the machine defining its task").

@dataclass
class ScoringPolynomial:
    """
    Linear combination of board features used to evaluate a position.
    Paper: "a number of parameters which are thought to have something to do
    with the game, but whose correct signs and relative weights are unknown."
    """
    terms: list[ScoringTerm] = field(default_factory=list)

    def evaluate(self, feature_values: dict[str, float]) -> float:
        """Dot product of coefficients and feature values."""
        return sum(
            t.coefficient * feature_values.get(t.name, 0.0)
            for t in self.terms
        )

def make_default_polynomial() -> ScoringPolynomial:
    """
    Piece advantage is the dominant non-terminal term.
    Kings weighted 3:2 vs ordinary pieces (paper: "trade three men for two kings").
    """
    return ScoringPolynomial(terms=[
        ScoringTerm("piece_advantage",    1.0),   # dominant term; sign fixed
        ScoringTerm("king_advantage",     1.5),   # kings worth 3/2 of a piece
        ScoringTerm("center_control",     0.1),   # intermediate goal
        ScoringTerm("mobility",           0.1),
        ScoringTerm("back_row_bridge",    0.05),
    ])

# ── Look-Ahead Tree / Minimax ──────────────────────────────────────────────────
# "The look-ahead procedure is carried several moves in advance ... The
#  resulting board positions are then scored in terms of their relative value
#  to the machine." (§ The basic checker-playing program)
# "an analysis must be made proceeding backward from the evaluated board
#  positions through the 'tree' of possible moves, each time with consideration
#  of the intent of the side whose move is being examined, assuming that the
#  opponent would always attempt to minimize the machine's score while the
#  machine acts to maximize its score." — this is minimax.

@dataclass
class SearchNode:
    """
    A node in the look-ahead tree. Paper: tree can extend to 20 levels.
    Machine maximizes; opponent minimizes (paper's minimax description).
    """
    position:  BoardPosition
    depth:     int
    score:     float                     = 0.0
    children:  list["SearchNode"]        = field(default_factory=list)
    is_machine_turn: bool                = True   # True → maximize; False → minimize

def minimax(
    node: SearchNode,
    depth_limit: int,
    poly:  ScoringPolynomial,
    features_fn: "object",   # callable: BoardPosition → dict[str, float]; stubbed
) -> float:
    """
    Minimax look-ahead (paper §).
    Machine maximizes, opponent minimizes at each ply.
    Terminal nodes evaluated with scoring polynomial.
    """
    if depth_limit == 0 or not node.children:
        # evaluate with polynomial — feature extraction is stubbed
        return node.score

    if node.is_machine_turn:
        best = float("-inf")
        for child in node.children:
            val = minimax(child, depth_limit - 1, poly, features_fn)
            best = max(best, val)
        return best
    else:
        best = float("inf")
        for child in node.children:
            val = minimax(child, depth_limit - 1, poly, features_fn)
            best = min(best, val)
        return best

# ── Rote Learning ─────────────────────────────────────────────────────────────
# Paper's first learning method: memorize (position → score) pairs so that
# previously evaluated positions need not be re-searched.
# "The program also remembers the evaluations for a large number of board
#  positions encountered during earlier play." (rote learning section)

@dataclass
class RoteMemory:
    """
    Hash table of board_position → (score, depth_at_which_computed).
    Saves re-evaluating positions seen in prior games.
    Older/shallower entries are displaced by newer/deeper ones (bounded size).
    """
    table:    dict[int, tuple[float, int]] = field(default_factory=dict)
    capacity: int                          = 100_000

    def _key(self, pos: BoardPosition) -> int:
        """Collapse four bit-masks into one integer key."""
        return (pos.machine_pieces
                | (pos.machine_kings   << 32)
                | (pos.opponent_pieces << 64)
                | (pos.opponent_kings  << 96))

    def store(self, pos: BoardPosition, score: float, depth: int) -> None:
        key = self._key(pos)
        existing = self.table.get(key)
        if existing is None or depth >= existing[1]:
            if len(self.table) >= self.capacity:
                # evict arbitrary entry (paper uses age/depth heuristic)
                oldest = next(iter(self.table))
                del self.table[oldest]
            self.table[key] = (score, depth)

    def lookup(self, pos: BoardPosition) -> Optional[tuple[float, int]]:
        return self.table.get(self._key(pos))

# ── Generalization Learning ────────────────────────────────────────────────────
# Paper's second learning method: adjust coefficients of the scoring polynomial
# using alpha-style credit assignment — compare the polynomial's predicted
# score at the root with the backed-up minimax value after look-ahead.
# "A comparison is made between the backed-up value and the static value of
#  the position as computed by the evaluation routine." (generalization section)
# If the backed-up value differs, the polynomial terms are updated to narrow
# the gap — an early form of temporal-difference learning.

@dataclass
class GeneralizationLearner:
    """
    Adjusts polynomial coefficients by comparing static eval to backed-up
    look-ahead score. Paper: coefficients updated so static and backed-up
    values converge over games.
    """
    poly:         ScoringPolynomial
    learning_rate: float = 0.01

    def update(
        self,
        static_score:   float,
        backed_up_score: float,
        feature_values: dict[str, float],
    ) -> None:
        """
        Reduce the difference between static polynomial evaluation and
        the value found by deeper search.
        Paper: 'the terms in the polynomial are modified so as to minimize
        the differences in the evaluations as the look-ahead proceeds.'
        """
        error = backed_up_score - static_score
        for term in self.poly.terms:
            term.coefficient += self.learning_rate * error * feature_values.get(term.name, 0.0)

# ── Two-Approach Distinction ───────────────────────────────────────────────────
# Paper distinguishes two approaches to machine learning (introduction):
#   Neural Net Approach — randomly connected switching nets; reward/punishment;
#                         general-purpose but impractical for current hardware.
#   Organized Network   — designed to learn specific things; requires reprogramming
#                         per task but achievable now.
# Samuel explicitly chose the second approach.

class LearningApproach:
    NEURAL_NET   = "neural_net"    # paper: "Neural-Net Approach"
    ORGANIZED    = "organized"     # paper: "highly organized network"; Samuel's choice

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_polynomial_eval() -> None:
    # Verify scoring polynomial evaluates correctly for a given feature set.
    poly = make_default_polynomial()
    features = {"piece_advantage": 2.0, "king_advantage": 1.0, "mobility": 3.0}
    score = poly.evaluate(features)
    # 2.0*1.0 + 1.0*1.5 + 3.0*0.1 = 3.8
    assert abs(score - 3.8) < 1e-9

def test_example_rote_memory() -> None:
    # Verify store and lookup of a board position.
    mem = RoteMemory()
    pos = BoardPosition(machine_pieces=0b1010, opponent_pieces=0b0101)
    mem.store(pos, score=0.5, depth=4)
    result = mem.lookup(pos)
    assert result is not None
    assert result[0] == 0.5 and result[1] == 4

def test_example_generalization_update() -> None:
    # A backed-up score higher than static should push piece_advantage coefficient up.
    poly = ScoringPolynomial(terms=[ScoringTerm("piece_advantage", 1.0)])
    learner = GeneralizationLearner(poly=poly, learning_rate=0.1)
    learner.update(static_score=0.0, backed_up_score=1.0, feature_values={"piece_advantage": 1.0})
    assert poly.terms[0].coefficient > 1.0

def test_example_minimax_single_level() -> None:
    # With depth_limit=0, minimax returns the node's own score.
    pos = BoardPosition()
    node = SearchNode(position=pos, depth=0, score=0.7)
    val = minimax(node, depth_limit=0, poly=make_default_polynomial(), features_fn=None)
    assert val == 0.7

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: alpha-beta pruning — paper alludes to "and other methods" but does not describe it as a core contribution
# uncovered: signature table / property list parameter selection — secondary mechanism for parameter discovery
# uncovered: book learning (opening move table) — engineering detail, not core learning contribution
# uncovered: actual checkers move generation — domain mechanics, not the ML contribution
# uncovered: IBM 704 bit-manipulation details — implementation artifact
