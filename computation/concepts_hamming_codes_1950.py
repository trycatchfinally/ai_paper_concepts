"""
Hamming (1950) — "Error Detecting and Error Correcting Codes"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass


# ── Systematic Code Structure ─────────────────────────────────────────────────
# §1: A systematic code has n binary digits, where m are information digits and
# k = n − m are check digits.
# Redundancy R = n/m (ratio of transmitted digits to information digits).
# The codes discussed here use parity checks over selected positions.

@dataclass(frozen=True)
class SystematicCode:
    """
    Parameters of a systematic binary error-correcting code (§1, §7).
    Condition for single-error correction: 2^k ≥ n + 1, i.e., k ≥ ⌈log2(n+1)⌉.
    """
    n: int   # total symbol length in bits (information + check positions)
    m: int   # number of information bits
    k: int   # number of check bits; k = n - m

    @property
    def redundancy(self) -> float:
        """R = n/m; measures transmission overhead (§1)."""
        return self.n / self.m if self.m > 0 else float("inf")

    def can_correct_single_error(self) -> bool:
        """Condition from §3: 2^k >= n + 1 (check number must address all n+1 cases)."""
        return bool((2 ** self.k) >= self.n + 1)


# Table I from the paper: minimum check bits needed for given information bits
HAMMING_TABLE: list[SystematicCode] = [
    SystematicCode(n=1,  m=0, k=1),
    SystematicCode(n=3,  m=1, k=2),
    SystematicCode(n=7,  m=4, k=3),   # the primary worked example (§3)
    SystematicCode(n=15, m=11, k=4),
    SystematicCode(n=31, m=26, k=5),
]


# ── Hamming Distance (the geometric model) ────────────────────────────────────
# §5: Identify code symbols with vertices of a unit n-dimensional hypercube.
# Distance D(x, y) = number of coordinates where x and y differ.
# This is the Hamming distance — the number of bit positions that differ.
# A single error moves a code point exactly 1 unit in this space.
#
# Key table (§5 Table V):
#   min distance 1 → uniqueness only
#   min distance 2 → single error detection
#   min distance 3 → single error correction
#   min distance 4 → single error correction + double error detection
#   min distance 5 → double error correction

def hamming_distance(x: list[int], y: list[int]) -> int:
    """
    Count the number of bit positions where x and y differ (§5).
    Paper: "D(x, y) is the same as the least number of edges traversed from x to y."
    """
    assert len(x) == len(y)
    return sum(xi != yi for xi, yi in zip(x, y))


def min_distance(codewords: list[list[int]]) -> int:
    """Return the minimum Hamming distance between any two distinct codewords (§5)."""
    if len(codewords) < 2:
        return 0
    d_min = len(codewords[0]) + 1
    for i in range(len(codewords)):
        for j in range(i + 1, len(codewords)):
            d = hamming_distance(codewords[i], codewords[j])
            if d < d_min:
                d_min = d
    return d_min


# ── Error Detection Capability ────────────────────────────────────────────────
# §5 Table V: capability of a code with given minimum distance.
# To detect d errors: minimum distance must be ≥ d + 1.
# To correct t errors: minimum distance must be ≥ 2t + 1.
# To correct t errors AND detect d > t additional errors: min distance ≥ t + d + 1.

def can_detect(min_dist: int) -> int:
    """Max number of errors guaranteed detectable with given minimum distance."""
    return min_dist - 1

def can_correct(min_dist: int) -> int:
    """Max number of errors guaranteed correctable with given minimum distance."""
    return (min_dist - 1) // 2


# ── Check Positions: Powers of 2 ──────────────────────────────────────────────
# §3: Check positions are placed at powers of 2 (positions 1, 2, 4, 8, ...).
# This makes setting check bits independent of each other.
# Check bit at position 2^i covers all positions that have a 1 in bit i of their
# binary representation.
#
# Example for n=7 (§3):
#   Check position 1 covers: 1, 3, 5, 7     (binary: _1)
#   Check position 2 covers: 2, 3, 6, 7     (binary: 1_)
#   Check position 4 covers: 4, 5, 6, 7     (binary: 1__)
#   Information positions: 3, 5, 6, 7

def check_positions(n: int) -> list[int]:
    """Return the check positions (powers of 2 ≤ n) for an n-bit Hamming code."""
    return [2**i for i in range(n.bit_length()) if 2**i <= n]

def information_positions(n: int) -> list[int]:
    """Return information positions (non-powers-of-2 ≤ n)."""
    checks = set(check_positions(n))
    return [p for p in range(1, n + 1) if p not in checks]

def positions_covered_by_check(check_pos: int, n: int) -> list[int]:
    """Return all positions 1..n whose binary representation has a 1 in the bit position of check_pos (§3)."""
    bit_index = check_pos.bit_length() - 1   # 0-indexed bit position (check_pos = 2^bit_index)
    return [p for p in range(1, n + 1) if (p >> bit_index) & 1]


# ── Encoding: Hamming(7,4) ────────────────────────────────────────────────────
# §3 worked example: 7-position code with m=4 information bits.
# Information positions: 3, 5, 6, 7
# Check positions: 1, 2, 4
# Check bit j = even parity over the positions it covers (including itself).

def encode_hamming_7_4(data: list[int]) -> list[int]:
    """
    Encode 4 information bits into a 7-bit Hamming codeword.
    data[0..3] placed at positions 3, 5, 6, 7 (1-indexed); §3 Table III.
    Check bits at positions 1, 2, 4 set for even parity.
    """
    assert len(data) == 4
    codeword = [0] * 8   # 1-indexed; position 0 unused

    # place information bits at information positions (1-indexed)
    info_pos = information_positions(7)
    for i, pos in enumerate(info_pos):
        codeword[pos] = data[i]

    # compute check bits for even parity
    for cp in check_positions(7):
        covered = positions_covered_by_check(cp, 7)
        # exclude check position itself from parity sum of others, then set
        parity = 0
        for p in covered:
            if p != cp:
                parity ^= codeword[p]
        codeword[cp] = parity

    return codeword[1:]   # return 7-element list (0-indexed from here on)


# ── Decoding and Error Location: Checking Number ─────────────────────────────
# §3: Apply the k parity checks in order. For each check:
#   - If parity agrees with check position value → write 0
#   - If parity disagrees → write 1
# Read the resulting sequence of 0s and 1s as a binary number.
# This number is the "checking number" (paper's term).
# Value = 0: no error. Value j (1..n): bit j is in error → flip it.

def checking_number(received: list[int]) -> int:
    """
    Compute the error-position indicator from a received 7-bit word (§3).
    received is 0-indexed; internally we work 1-indexed.
    Returns 0 (no error) or the 1-indexed position of the bit in error.
    """
    assert len(received) == 7
    word = [0] + received   # shift to 1-indexed

    syndrome = 0
    for i, cp in enumerate(check_positions(7)):
        covered = positions_covered_by_check(cp, 7)
        parity = 0
        for p in covered:
            parity ^= word[p]
        if parity != 0:
            syndrome |= (1 << i)   # the i-th check failed → set the i-th syndrome bit
    return syndrome   # syndrome = position of the error (0 = no error)


def decode_hamming_7_4(received: list[int]) -> list[int]:
    """
    Decode a received 7-bit word, correcting up to 1 error.
    Returns the 4 information bits.
    """
    corrected = list(received)
    err_pos = checking_number(received)   # 1-indexed
    if err_pos != 0:
        corrected[err_pos - 1] ^= 1      # flip the erroneous bit (back to 0-indexed)
    # extract information bits from positions 3,5,6,7 (1-indexed → 2,4,5,6 zero-indexed)
    info_pos_zero = [p - 1 for p in information_positions(7)]
    return [corrected[p] for p in info_pos_zero]


# ── SECDED: Adding a Global Parity Bit ───────────────────────────────────────
# §4: Single Error Correcting + Double Error Detecting code.
# Add one more bit (position n+1) that checks all previous n positions.
# Three cases:
#   No error:      last check passes; syndrome = 0 → no error
#   Single error:  last check fails; syndrome gives position → correct it
#   Double error:  last check passes; syndrome ≠ 0 → double error detected (not correctable)
# Table IV in §4 shows the 8-bit extension of the 7-bit code.

def encode_hamming_8_4(data: list[int]) -> list[int]:
    """
    Encode to 8-bit SECDED: 7-bit Hamming code plus one global parity bit (§4).
    """
    cw7 = encode_hamming_7_4(data)
    global_parity = 0
    for b in cw7:
        global_parity ^= b
    return cw7 + [global_parity]


# ── Sphere-Packing Bound ──────────────────────────────────────────────────────
# §7: Upper bound on number of codewords for single-error-correcting code.
# Each codeword is surrounded by a sphere of radius 1 with n+1 points.
# No two spheres can share a point (min distance 3 requirement).
# Therefore: 2^n / (n + 1) ≥ number of codewords.
# Hamming codes meet this bound exactly — they are perfect codes.

def sphere_packing_bound(n: int, t: int) -> float:
    """
    Maximum number of codewords in an n-bit code correcting t errors (§7, §9).
    Sphere of radius t has sum_{i=0}^{t} C(n,i) points.
    """
    from math import comb
    sphere_size: int = sum(comb(n, i) for i in range(t + 1))
    return float(2 ** n) / sphere_size


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_hamming_7_4_round_trip() -> None:
    # §3 Table III: encode, introduce an error, correct it
    data = [1, 1, 0, 0]   # decimal 12 in paper's example
    codeword = encode_hamming_7_4(data)
    assert len(codeword) == 7

    # introduce single-bit error at position 5 (1-indexed), i.e. index 4 (0-indexed)
    corrupted = list(codeword)
    corrupted[4] ^= 1   # paper example: change 1→0 at position 5

    # syndrome should detect position 5
    err = checking_number(corrupted)
    assert err == 5   # paper says checking number = 5

    # decode recovers original data
    recovered = decode_hamming_7_4(corrupted)
    assert recovered == data


def test_example_check_positions_coverage() -> None:
    # §3: check positions for n=7 are 1, 2, 4
    assert check_positions(7) == [1, 2, 4]
    # information positions are 3, 5, 6, 7
    assert information_positions(7) == [3, 5, 6, 7]
    # position 5 (binary 101) is covered by check positions 1 and 4 (not 2)
    assert 5 in positions_covered_by_check(1, 7)
    assert 5 not in positions_covered_by_check(2, 7)
    assert 5 in positions_covered_by_check(4, 7)


def test_example_sphere_packing_bound() -> None:
    # §7: for n=7, t=1: bound is 2^7 / 8 = 16 — Hamming(7,4) achieves exactly 16 codewords
    bound = sphere_packing_bound(7, 1)
    assert bound == 16.0


def test_example_distance_determines_capability() -> None:
    # §5 Table V: code with min distance 3 can correct 1 error, detect 2
    assert can_correct(3) == 1
    assert can_detect(3)  == 2
    # code with min distance 4 adds double-error detection
    assert can_correct(4) == 1   # still corrects 1
    assert can_detect(4)  == 3   # detects up to 3


def test_example_secded() -> None:
    # §4: 8-bit SECDED code from 4-bit data
    data = [1, 0, 1, 1]
    cw8 = encode_hamming_8_4(data)
    assert len(cw8) == 8
    # global parity = XOR of all 8 bits = 0 for a valid codeword
    assert sum(cw8) % 2 == 0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: non-systematic codes (§9 example) — the paper shows a 6-symbol
#            non-systematic code meeting single-error correction; no systematic
#            construction known; code is given by exhaustive enumeration
# uncovered: equivalence of codes under position interchange / complementation (§5) —
#            the equivalence relation reduces classification work; argument is
#            combinatorial, not algorithmic
# uncovered: bounds for minimum distance ≥ 5 (§9) — sphere-packing bound is too
#            loose for d ≥ 5; no tight construction known as of 1950
# uncovered: economics and circuit design for encoding/decoding (§1) —
#            Hamming explicitly excludes this; it is an engineering design problem
#            separate from the combinatorial theory
