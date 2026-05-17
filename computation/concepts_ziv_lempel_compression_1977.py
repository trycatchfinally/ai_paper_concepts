"""
Ziv & Lempel, 1977 — "A Universal Algorithm for Sequential Data Compression"
IEEE Transactions on Information Theory, Vol. IT-23, No. 3, May 1977.

NOTE: Learning artifact only. Implements the LZ77 sliding-window algorithm
described in the paper to make its key ideas concrete and testable.
Not a production compressor. Covers the core encode/decode loop and the
universality argument through worked examples.
"""
# fmt: off
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


# ─── Data structures ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Pointer:
    """
    A single LZ77 output token.

    The paper transmits each copied segment as a pair (buffer_address, length)
    plus one literal byte for the character that broke the match.

    offset  – distance back into the sliding window (1 = previous byte).
              0 means no match was found; literal only.
    length  – number of bytes copied from the back-reference.
    literal – the byte that follows the copied segment (may be b'' at EOF).
    """
    offset: int
    length: int
    literal: bytes


# ─── Algorithm ──────────────────────────────────────────────────────────────

def lz77_encode(
    data: bytes,
    window_size: int = 255,
    lookahead_size: int = 15,
) -> list[Pointer]:
    """
    Encode *data* using the LZ77 sliding-window algorithm.

    The paper describes encoding "future segments of the source-output via
    maximum-length copying from a buffer containing the recent past output."
    The transmitted codeword for each segment is the buffer address (offset)
    and the length of the copied segment, followed by one new literal byte.

    Parameters
    ----------
    data          : raw bytes to compress
    window_size   : size of the look-back search buffer (the "recent past")
    lookahead_size: maximum match length searched in the lookahead buffer
    """
    tokens: list[Pointer] = []
    pos = 0

    while pos < len(data):
        best_offset = 0
        best_length = 0

        # Search the sliding window for the longest match.
        window_start = max(0, pos - window_size)
        window = data[window_start:pos]

        for i in range(len(window)):
            length = 0
            while (
                length < lookahead_size
                and pos + length < len(data)
                and window[i + length % (pos - window_start - i)] == data[pos + length]
            ):
                length += 1
                if i + length % max(1, pos - window_start - i) >= len(window):
                    break

            if length > best_length:
                best_length = length
                best_offset = len(window) - i

        literal = data[pos + best_length : pos + best_length + 1]
        tokens.append(Pointer(
            offset=best_offset,
            length=best_length,
            literal=literal,
        ))
        pos += best_length + (1 if literal else 0)

    return tokens


def lz77_decode(tokens: list[Pointer]) -> bytes:
    """
    Reconstruct the original byte sequence from LZ77 tokens.

    Given the buffer address and copy length in each Pointer, the decoder
    replays the same copying procedure: it reaches back *offset* bytes into
    already-decoded output, copies *length* bytes, then appends the literal.
    """
    output = bytearray()

    for token in tokens:
        if token.length > 0 and token.offset > 0:
            start = len(output) - token.offset
            # Copy byte-by-byte to support run-length overlapping matches.
            for i in range(token.length):
                output.append(output[start + i])
        output.extend(token.literal)

    return bytes(output)


# ─── Universality metric ─────────────────────────────────────────────────────

def compression_ratio(original: bytes, tokens: list[Pointer]) -> float:
    """
    Approximate compression ratio (compressed / original).

    The paper shows this ratio uniformly approaches the theoretical lower
    bound as sequence length grows, *without* prior knowledge of the source.
    A value < 1.0 means the encoding is shorter than the raw input.

    We estimate compressed size by counting bits:
      - offset  : log2(window_size) bits
      - length  : log2(lookahead_size) bits
      - literal : 8 bits
    """
    import math
    if not original:
        return 0.0
    window_bits = math.ceil(math.log2(256))      # fixed for this estimate
    length_bits = math.ceil(math.log2(16))        # fixed for this estimate
    literal_bits = 8
    bits_per_token = window_bits + length_bits + literal_bits
    compressed_bits = len(tokens) * bits_per_token
    original_bits = len(original) * 8
    return compressed_bits / original_bits


def token_stream(tokens: list[Pointer]) -> Iterator[str]:
    """Yield human-readable token descriptions for inspection."""
    for t in tokens:
        lit = t.literal.decode("latin-1") if t.literal else "<EOF>"
        yield f"(offset={t.offset}, len={t.length}, lit={lit!r})"


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_example_roundtrip_simple() -> None:
    """Encode then decode recovers the original bytes exactly."""
    original = b"abcabcabc"
    tokens = lz77_encode(original)
    recovered = lz77_decode(tokens)
    assert recovered == original, f"roundtrip failed: {recovered!r} != {original!r}"


def test_example_roundtrip_repetitive() -> None:
    """
    Highly repetitive data produces far fewer tokens than bytes.

    The paper's universality argument: for sources with regularities, the
    sliding-window copy finds long back-references, so the token count grows
    much slower than the input length.
    """
    original = b"aaaa" * 64   # 256 bytes of repeated 'a'
    tokens = lz77_encode(original)
    recovered = lz77_decode(tokens)
    assert recovered == original
    # Repetitive data should compress: fewer tokens than raw bytes.
    assert len(tokens) < len(original)


def test_example_roundtrip_random_like() -> None:
    """Incompressible data still round-trips correctly, just with more tokens."""
    # Pseudo-random but deterministic byte sequence.
    original = bytes((i * 37 + 13) % 256 for i in range(128))
    tokens = lz77_encode(original)
    recovered = lz77_decode(tokens)
    assert recovered == original


def test_example_token_structure() -> None:
    """
    Verify the (offset, length, literal) triple for a known input.

    "abcabc": after encoding "abc" as literals, the encoder finds "abc"
    again in the window and emits a back-reference instead of raw bytes.
    """
    tokens = lz77_encode(b"abcabc")
    # First three tokens must be literal-only (no back-reference).
    assert tokens[0] == Pointer(offset=0, length=0, literal=b"a")
    assert tokens[1] == Pointer(offset=0, length=0, literal=b"b")
    assert tokens[2] == Pointer(offset=0, length=0, literal=b"c")
    # Fourth token must reference the prior "abc" with a non-zero length.
    combined_literal = b"".join(t.literal for t in tokens[3:])
    combined_ref_len = sum(t.length for t in tokens[3:])
    assert combined_ref_len >= 2, "expected at least one back-reference match"
    assert b"abc"[: combined_ref_len] + combined_literal == b"abc"


def test_example_compression_ratio_improves_with_repetition() -> None:
    """
    More repetition → better compression ratio.

    This mirrors the paper's core claim: the universal code's efficiency
    grows with source regularity, uniformly approaching the theoretical bound.
    """
    short_rep = b"ab" * 4
    long_rep  = b"ab" * 64

    ratio_short = compression_ratio(short_rep, lz77_encode(short_rep))
    ratio_long  = compression_ratio(long_rep,  lz77_encode(long_rep))
    assert ratio_long < ratio_short, (
        f"longer repetitive input should compress better: "
        f"ratio_short={ratio_short:.3f}, ratio_long={ratio_long:.3f}"
    )


def test_example_no_prior_knowledge_needed() -> None:
    """
    The algorithm requires no statistical model of the source.

    Same code handles ASCII text, binary, and mixed content without
    pre-specifying source parameters — the defining property of universality.
    """
    inputs = [
        b"hello world hello world",
        bytes(range(256)),
        b"\x00\xff" * 50,
        b"the quick brown fox jumps over the lazy dog",
    ]
    for data in inputs:
        tokens = lz77_encode(data)
        assert lz77_decode(tokens) == data, f"roundtrip failed for {data[:20]!r}..."


def test_example_decoder_handles_overlapping_match() -> None:
    """
    Overlapping back-references implement run-length expansion.

    When offset < length the decoder copies bytes that it is simultaneously
    producing — a legal and useful case the paper's copying procedure supports.
    For example, encoding "aaaa" may produce a token that says 'copy 3 bytes
    from 1 byte back', expanding a single 'a' into a run.
    """
    # Manually construct a token that triggers overlap.
    tokens = [
        Pointer(offset=0, length=0, literal=b"a"),   # emit 'a'
        Pointer(offset=1, length=3, literal=b""),    # copy 'a' three times
    ]
    result = lz77_decode(tokens)
    assert result == b"aaaa", f"expected b'aaaa', got {result!r}"


# ── Uncovered ──
# - Formal proof that compression ratio approaches H(S) (source entropy) as n→∞.
# - Complexity-class analysis: the paper derives explicit upper bounds on
#   redundancy as a function of sequence length and alphabet size.
# - Variable-to-block (V→B) and block-to-variable (B→V) code-book comparisons
#   used to establish the universality bounds.
# - The nonprobabilistic source model (Lempel-Ziv complexity of finite sequences,
#   from their 1976 predecessor paper) that underpins the efficiency analysis.
# - Error-propagation analysis: the paper notes susceptibility to channel errors
#   because a single corrupted codeword corrupts all subsequent output.
# - Arithmetic coding of the (offset, length, literal) triples for further gain.
# - LZ78 / LZW dictionary-based variants introduced in the 1978 sequel.
