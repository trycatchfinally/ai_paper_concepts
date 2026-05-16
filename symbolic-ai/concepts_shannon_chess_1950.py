"""
Shannon (1950) — "Programming a Computer for Playing Chess"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── §5: Board representation ──────────────────────────────────────────────────

# Paper encodes each square as an integer in [-6, +6]; White positive, Black negative.
# 0 = empty; P=±1, N=±2, B=±3, R=±4, Q=±5, K=±6  (§5)
EMPTY    = 0
W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING = 1, 2, 3, 4, 5, 6
B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING = -1, -2, -3, -4, -5, -6

Board = list[int]   # paper: "a sequence of 64 numbers each lying between -6 and +6" (§5)


@dataclass
class Position:
    board: Board = field(default_factory=lambda: [EMPTY] * 64)
    side:  int   = 1      # paper: lambda; +1 = White to move, -1 = Black to move (§5)

    @classmethod
    def initial(cls) -> Position:
        # Paper gives the starting array explicitly; indices 0-7 = rank 1 (White back rank) (§5)
        board: Board = (
            [W_ROOK, W_KNIGHT, W_BISHOP, W_QUEEN, W_KING, W_BISHOP, W_KNIGHT, W_ROOK]
          + [W_PAWN]  * 8
          + [EMPTY]   * 32
          + [B_PAWN]  * 8
          + [B_ROOK, B_KNIGHT, B_BISHOP, B_QUEEN, B_KING, B_BISHOP, B_KNIGHT, B_ROOK]
        )
        return cls(board=board, side=1)


class Move(NamedTuple):
    from_sq:   int      # paper: square a (§5)
    to_sq:     int      # paper: square b (§5)
    promotion: int = 0  # paper: c — piece type when a pawn promotes (§5)


# ── §3, Appendix: Evaluation function f(P) ────────────────────────────────────

# Piece values from §3.  King=200 so checkmate dominates every other term.
PIECE_VALUE: dict[int, float] = {
    1:   1.0,   # pawn
    2:   3.0,   # knight
    3:   3.0,   # bishop
    4:   5.0,   # rook
    5:   9.0,   # queen
    6: 200.0,   # king — paper: "anything greater than the maximum of all other terms" (§3)
}


def material_score(pos: Position) -> float:
    # §3: "add the numbers of pieces for the two sides with these coefficients"
    total = 0.0
    for sq in pos.board:
        if sq != EMPTY:
            sign   = 1 if sq > 0 else -1
            total += pos.side * PIECE_VALUE[abs(sq)] * sign
    return total


def doubled_pawns(pos: Position, side: int) -> int:
    # Appendix §(2a): "doubled … pawns" penalty
    pawn        = W_PAWN if side > 0 else B_PAWN
    file_counts = [0] * 8
    for idx, piece in enumerate(pos.board):
        if piece == pawn:
            file_counts[idx % 8] += 1
    return sum(max(0, c - 1) for c in file_counts)


def mobility(pos: Position, side: int) -> int:
    # §3, Appendix §5: "M = White mobility (measured as the number of legal moves available)"
    return len(generate_pseudo_moves(pos, side))  # stub — full legality check omitted


def evaluate(pos: Position) -> float:
    # paper: f(P); approximate, not exact (§3)
    # Formula from §3:
    #   f(P) = 200(K-K') + 9(Q-Q') + 5(R-R') + 3(B-B'+N-N') + (P-P')
    #          - 0.5(D-D'+S-S'+I-I') + 0.1(M-M') + …
    mat     = material_score(pos)
    doubled = doubled_pawns(pos, 1) - doubled_pawns(pos, -1)   # D-D' (§3)
    mob     = mobility(pos, 1)      - mobility(pos, -1)         # M-M' (§3)
    return mat - 0.5 * doubled + 0.1 * mob                      # coefficients from §3


# ── §6: Quiescence test g(P) ──────────────────────────────────────────────────

def is_quiescent(pos: Position) -> bool:
    # paper: g(P); determines whether evaluating f(P) is meaningful (§6)
    # g(P) = 0 (stable) when no piece is en prise and no check exists.
    # Full attack-detection omitted — always returns True here.
    return True   # stub


# ── §6: Move-worthiness h(P, M) ───────────────────────────────────────────────

def worthiness(pos: Position, move: Move) -> float:
    # paper: h(P,M); selective search filter for Type B strategy (§6)
    # "large values for all forceful moves (check, captures and attacking moves)" (§6)
    target = pos.board[move.to_sq]
    if target != EMPTY:
        return float(PIECE_VALUE[abs(target)])  # captures ranked by victim value
    return 0.1                                  # quiet moves rank lowest


# ── §5: Subprograms T0–T9 ─────────────────────────────────────────────────────

def apply_move(pos: Position, move: Move) -> Position:
    # paper: T0 — "makes move (a,b,c) in position P to obtain the resulting position" (§5)
    board = list(pos.board)
    piece = board[move.from_sq]
    board[move.from_sq] = EMPTY
    if move.promotion:
        board[move.to_sq] = move.promotion * pos.side  # §5 step 3: pawn becomes piece c
    else:
        board[move.to_sq] = piece
    return Position(board=board, side=-pos.side)       # §5 step 4: "sign of lambda changed"


def generate_pseudo_moves(pos: Position, side: int) -> list[Move]:
    # paper: T7 — "makes list of all possible moves in a given position" (§5)
    # Calls T1..T6 per piece; legality (king-in-check) is checked afterward in T7 step 3.
    moves: list[Move] = []
    for idx, piece in enumerate(pos.board):
        if piece * side > 0:  # paper: "if lambda*x is positive start corresponding piece program" (§5)
            moves.extend(_piece_moves(pos, idx, piece))
    return moves


def _piece_moves(pos: Position, sq: int, piece: int) -> list[Move]:
    # paper: T1–T6; each piece type has its own subprogram (§5)
    # Only bishop (T3) is described in detail; rook (T4) and queen (T5) analogous.
    abs_piece = abs(piece)
    if abs_piece == W_BISHOP:
        return _sliding_moves(pos, sq, [(1, 1), (1, -1), (-1, 1), (-1, -1)])   # T3 (§5)
    if abs_piece == W_ROOK:
        return _sliding_moves(pos, sq, [(1, 0), (-1, 0), (0, 1), (0, -1)])     # T4
    if abs_piece == W_QUEEN:
        # paper: "T5 can be a combination of the bishop and rook programs, T3 and T4" (§5)
        return (
            _sliding_moves(pos, sq, [(1, 1), (1, -1), (-1, 1), (-1, -1)])
          + _sliding_moves(pos, sq, [(1, 0), (-1, 0), (0, 1), (0, -1)])
        )
    return []   # T1 (pawn), T2 (knight), T6 (king) stubbed


def _sliding_moves(pos: Position, sq: int, directions: list[tuple[int, int]]) -> list[Move]:
    # paper: T3 bishop program — slide along diagonal until blocked or capture (§5)
    moves: list[Move] = []
    rank, file = divmod(sq, 8)
    for dr, df in directions:
        r, f = rank + dr, file + df
        while 0 <= r < 8 and 0 <= f < 8:
            target = pos.board[r * 8 + f]
            if target == EMPTY:
                moves.append(Move(sq, r * 8 + f))   # §5 T3 step 2: "list the move … start over"
                r += dr; f += df
            elif target * pos.side < 0:              # opponent piece — capture and stop
                moves.append(Move(sq, r * 8 + f))   # §5 T3: "opponent's piece — list the move and continue"
                break
            else:                                    # own piece — stop
                break
    return moves


# ── §4: Type A strategy — full-width minimax ──────────────────────────────────

MAX_DEPTH = 3   # paper: "three moves deep" (§5–6); deeper versions are "n-move strategy" (§4)


def minimax(pos: Position, depth: int, maximizing: bool) -> float:
    # paper: T9 master program; alternates max (White) and min (Black) (§4)
    # Implements formula (1): max_Mi min_Mij max_Mijk min_Mijkl f(…) (§4)
    if depth == 0 or is_quiescent(pos):
        return evaluate(pos)        # T8 applied at leaf nodes
    moves = generate_pseudo_moves(pos, pos.side)
    if not moves:
        return evaluate(pos)
    if maximizing:
        best = float("-inf")
        for move in moves:
            best = max(best, minimax(apply_move(pos, move), depth - 1, False))
        return best
    else:
        best = float("inf")
        for move in moves:
            best = min(best, minimax(apply_move(pos, move), depth - 1, True))
        return best


def type_a_best_move(pos: Position, depth: int = MAX_DEPTH) -> Move | None:
    # paper: Type A strategy — "all variations are considered out to a definite number of moves" (§4)
    moves = generate_pseudo_moves(pos, pos.side)
    if not moves:
        return None
    best_score = float("-inf")
    best_move: Move | None = None
    for move in moves:
        score = minimax(apply_move(pos, move), depth - 1, False)
        if score > best_score:
            best_score = score
            best_move  = move
    return best_move


# ── §6: Type B strategy — selective search ────────────────────────────────────

QUIESCENCE_MAX_DEPTH = 10   # paper: "always … at least two moves and never more, say, 10" (§6)
TYPE_B_DEPTH         = 3    # initial full-width ply before h-based pruning kicks in


def type_b_search(pos: Position, depth: int, h_threshold: float, maximizing: bool) -> float:
    # paper: Type B strategy; applies g(P) for quiescence and h(P,M) for move selection (§6)
    if depth <= 0 and is_quiescent(pos):
        return evaluate(pos)
    moves = generate_pseudo_moves(pos, pos.side)
    # paper: "as it gets further into the variation the requirements on h are set higher" (§6)
    filtered = [m for m in moves if worthiness(pos, m) >= h_threshold] or moves[:1]
    if not filtered:
        return evaluate(pos)
    if maximizing:
        return max(
            type_b_search(apply_move(pos, m), depth - 1, h_threshold * 1.5, False)
            for m in filtered
        )
    else:
        return min(
            type_b_search(apply_move(pos, m), depth - 1, h_threshold * 1.5, True)
            for m in filtered
        )


# ── §7: Statistical variation and opening book ────────────────────────────────

OpeningBook = dict[tuple[int, ...], list[Move]]  # "few hundred standard openings in slow-speed memory" (§7)


def choose_move(
    pos: Position,
    candidates: list[Move],
    scores: list[float],
    tolerance: float = 0.1,
) -> Move:
    # paper: "whenever there are two or more moves of nearly equal value … chooses from them at random" (§7)
    # Converts a deterministic pure strategy into a mixed strategy (§2).
    max_score = max(scores)
    near_best = [m for m, s in zip(candidates, scores) if s >= max_score - tolerance]
    return random.choice(near_best)


# ── §2: Game-theory framing ───────────────────────────────────────────────────

class GameResult(Enum):
    WHITE_WINS = "won for White"  # "White can force a win, however Black defends" (§2)
    DRAW       = "draw"           # "both sides can force at least a draw" (§2)
    BLACK_WINS = "won for Black"  # "Black can force a win, however White plays" (§2)

# Perfect minimax would determine GameResult for any position (§2), but the game
# tree has ~10^120 nodes — "more than 10^90 years to calculate the first move" (§2).
GAME_TREE_SIZE = 10 ** 120   # branching factor ~30 per ply, ~80 plies per game (§2)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_initial_position() -> None:
    # §5: starting board matches Shannon's explicit 64-integer sequence
    pos = Position.initial()
    assert pos.board[0]  == W_ROOK   # a1
    assert pos.board[4]  == W_KING   # e1
    assert pos.board[63] == B_ROOK   # h8
    assert pos.side == 1             # White to move


def test_example_evaluate_material() -> None:
    # §3: material_score returns 0.0 for the initial position (symmetric material)
    pos = Position.initial()
    assert material_score(pos) == 0.0


def test_example_apply_move() -> None:
    # T0 (§5): apply e2-e4 and verify side-to-move flips
    pos  = Position.initial()
    e2   = 1 * 8 + 4   # rank 1, file 4 (0-indexed) → index 12
    e4   = 3 * 8 + 4   # rank 3, file 4             → index 28
    pos2 = apply_move(pos, Move(from_sq=e2, to_sq=e4))
    assert pos2.board[e4] == W_PAWN
    assert pos2.board[e2] == EMPTY
    assert pos2.side == -1           # Black to move now


def test_example_sliding_bishop() -> None:
    # T3 (§5): bishop on a1 in an otherwise-empty board can reach 7 diagonals
    pos        = Position(board=[EMPTY] * 64, side=1)
    pos.board[0] = W_BISHOP          # a1 = index 0
    moves      = _sliding_moves(pos, 0, [(1, 1)])   # north-east diagonal only
    assert len(moves) == 7           # b2 through h8


def test_example_worthiness_captures_rank_higher() -> None:
    # §6: h(P,M) ranks captures above quiet moves
    pos          = Position.initial()
    pos.board[16] = B_PAWN           # plant opponent pawn on a3 (index 16, initially empty)
    capture_move  = Move(from_sq=0, to_sq=16)   # White piece "captures" on a3
    quiet_move    = Move(from_sq=0, to_sq=17)   # White piece moves to empty b3 (index 17)
    assert worthiness(pos, capture_move) > worthiness(pos, quiet_move)


def test_example_type_a_depth1() -> None:
    # §4/§5: minimax at depth=1 selects from available bishop/rook moves
    pos          = Position(board=[EMPTY] * 64, side=1)
    pos.board[0]  = W_BISHOP          # bishop on a1
    pos.board[63] = B_KING            # Black king on h8 (not blocking)
    pos.board[7]  = W_KING            # White king on h1
    move = type_a_best_move(pos, depth=1)
    assert move is not None
    assert isinstance(move, Move)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: pawn move generation (T1) — en passant and promotion rules, not the paper's focus
# uncovered: knight move generation (T2) — hop pattern; straightforward but verbose
# uncovered: king move generation (T6) — includes castling; omitted for brevity
# uncovered: legality check via king-in-check (T7 step 3) — requires full attack detection
# uncovered: 50-move draw rule — paper notes it in §2 but excludes it from the model
# uncovered: three-fold repetition rule — paper explicitly ignores it (§2)
# uncovered: self-improving program (§7) — Shannon's sketch of weight-tuning via game outcomes
# uncovered: "type position" strategy (§8) — pattern-matching approach Shannon describes but does not formalize
# uncovered: exact evaluation of Nim (§2) — mathematical theorem; code adds no insight
