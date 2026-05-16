"""
Shannon (1948) — "A Mathematical Theory of Communication"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Sequence

# ── Five-component communication system (§Introduction, Fig. 1) ──────────────

@dataclass
class CommunicationSystem:
    """
    Paper: "A communication system consists essentially of five parts:
    1. Information source  2. Transmitter  3. Channel  4. Receiver  5. Destination"
    """
    source_name:      str
    transmitter_name: str
    channel_name:     str
    receiver_name:    str
    destination_name: str
    # noise source is the sixth element (always present in real channels)
    noise_present:    bool = True


# ── Information measure: bits ─────────────────────────────────────────────────

def info_bits(n_messages: int) -> float:
    """
    Paper §Introduction: "If the number of messages in the set is finite then
    log₂(n) can be regarded as a measure of the information produced when one
    message is chosen from the set, all choices equally likely."
    Unit: bits (base 2).  Shannon credits J.W. Tukey for coining "bit."
    """
    if n_messages <= 0:
        raise ValueError("n_messages must be positive")
    return math.log2(n_messages)


def entropy(probs: Sequence[float]) -> float:
    """
    Shannon entropy H = -∑ p_i log₂ p_i   (Part I §2, equation for H).
    Paper: H is the measure of uncertainty / average information per symbol.
    Convention: 0 log 0 = 0 (limiting value as p → 0).
    """
    return -sum(p * math.log2(p) for p in probs if p > 0.0)


# ── Discrete noiseless channel capacity (Part I §1) ──────────────────────────

@dataclass
class DiscreteSymbol:
    """
    Paper §1: a discrete channel transmits a sequence of choices from a finite set.
    Each symbol S_i has a duration t_i seconds.
    """
    name:     str
    duration: float   # t_i in seconds


def channel_capacity_equal_duration(n_symbols: int, rate: float) -> float:
    """
    Simplest case (Part I §1): all symbols have the same duration and any sequence
    is allowed.  Channel capacity = log₂(n_symbols) × rate  [bits/second].
    Paper: "Each symbol represents five bits of information" (teletype example, 32 symbols).
    """
    return math.log2(n_symbols) * rate


# ── Stochastic source / Markov chain (Part I §2) ─────────────────────────────

@dataclass
class MarkovSource:
    """
    Paper §2: "A physical system … which produces such a sequence of symbols
    governed by a set of probabilities is known as a stochastic process."
    Source is modelled as an ergodic finite Markov chain over states.
    states[i][j] = transition probability from state i to state j.
    """
    symbols:     list[str]
    states:      list[str]
    transitions: list[list[float]]   # row = from-state; column = to-state
    # symbol_given_transition[i][j] = symbol emitted on transition i→j
    emissions:   list[list[str]]

    def stationary_distribution(self) -> list[float]:
        """
        Paper §2 proves ergodic sources have a unique stationary distribution.
        Placeholder: in practice computed by solving π P = π; return uniform here.
        """
        n = len(self.states)
        return [1.0 / n] * n  # stub — actual power-iteration not shown

    def source_entropy_rate(self) -> float:
        """
        Paper §2 (Theorem 3): H = -∑_i π_i ∑_j p_{ij} log p_{ij}
        Entropy rate of an ergodic Markov source.
        """
        pi  = self.stationary_distribution()
        h   = 0.0
        for i, row in enumerate(self.transitions):
            for p in row:
                if p > 0.0:
                    h -= pi[i] * p * math.log2(p)
        return h


# ── Redundancy and efficiency ─────────────────────────────────────────────────

def redundancy(source_entropy: float, max_entropy: float) -> float:
    """
    Paper §2: redundancy = 1 - (actual entropy / maximum entropy).
    English text has redundancy ~50% (Shannon estimates; later ~70% by extended tests).
    """
    if max_entropy == 0.0:
        return 0.0
    return 1.0 - source_entropy / max_entropy


# ── Noisy channel: mutual information and channel capacity (Part II §10) ──────

def binary_symmetric_channel_capacity(p_error: float) -> float:
    """
    Binary symmetric channel (BSC): each bit is flipped independently with
    probability p_error.
    C = 1 - H(p_error) = 1 + p log₂ p + (1-p) log₂(1-p)   [bits/use]
    Paper §10: capacity is the maximum rate at which information can be reliably sent.
    """
    if p_error == 0.0:
        return 1.0
    if p_error == 1.0:
        return 1.0      # flipping every bit is also deterministic; C = 1
    if p_error == 0.5:
        return 0.0      # completely random channel
    h_p = entropy([p_error, 1.0 - p_error])
    return 1.0 - h_p


# ── Fundamental theorem for noisy channel (Part II §11) ──────────────────────
#
# Paper Theorem 11: "If the capacity of a noisy channel is C and we are trying to
# send at rate R < C, then there exist codes such that the error probability can
# be made arbitrarily small."
# This is an existence theorem; we model the parameters, not the coding scheme.

@dataclass
class CodingParameters:
    """
    Parameters for the noisy-channel coding theorem.
    The theorem guarantees reliable communication exists when rate < capacity.
    """
    rate:            float   # R: information bits per channel use
    channel_capacity: float  # C: Shannon capacity of the channel

    def reliable_communication_possible(self) -> bool:
        """Paper §11: reliable transmission is possible iff R < C."""
        return self.rate < self.channel_capacity


# ── Continuous channel: bandwidth and Gaussian noise (Part III §24) ──────────

def gaussian_channel_capacity(bandwidth: float, signal_power: float, noise_power: float) -> float:
    """
    Paper §24: C = W log₂(1 + S/N)  [bits/second]
    W = bandwidth in Hz, S = signal power, N = noise power.
    The Shannon–Hartley theorem.
    """
    if noise_power <= 0.0:
        return float("inf")
    snr = signal_power / noise_power
    return bandwidth * math.log2(1.0 + snr)


# ── Encoding efficiency: variable-length codes ───────────────────────────────

@dataclass
class HuffmanCode:
    """
    Paper §9 (Theorem 9): one can encode a source so that the average code length
    approaches H.  Shannon shows optimal prefix-free codes achieve H ≤ L < H + 1.
    This dataclass represents the encoding table, not the construction algorithm.
    """
    symbol_probs:   dict[str, float]   # symbol → probability
    code_words:     dict[str, str]     # symbol → binary code word (e.g. "0", "110")

    def average_length(self) -> float:
        """Expected code-word length L = ∑ p_i × len(code_i)."""
        return sum(
            self.symbol_probs[s] * len(c)
            for s, c in self.code_words.items()
        )

    def source_entropy(self) -> float:
        return entropy(list(self.symbol_probs.values()))

    def efficiency(self) -> float:
        """Paper: efficiency = H / L.  Optimal code → efficiency → 1."""
        avg_len = self.average_length()
        return self.source_entropy() / avg_len if avg_len > 0 else 0.0


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_entropy_fair_coin() -> None:
    # fair coin: H = 1 bit
    h = entropy([0.5, 0.5])
    assert abs(h - 1.0) < 1e-9


def test_example_entropy_certain() -> None:
    # certain outcome: H = 0
    h = entropy([1.0, 0.0])
    assert abs(h - 0.0) < 1e-9


def test_example_info_bits_teletype() -> None:
    # teletype: 32 symbols → 5 bits each (paper §1)
    assert abs(info_bits(32) - 5.0) < 1e-9


def test_example_bsc_capacity() -> None:
    # BSC with no errors → capacity 1 bit/use
    assert abs(binary_symmetric_channel_capacity(0.0) - 1.0) < 1e-9
    # BSC with p=0.5 → capacity 0 (pure noise)
    assert abs(binary_symmetric_channel_capacity(0.5) - 0.0) < 1e-9


def test_example_gaussian_capacity() -> None:
    # doubling bandwidth doubles capacity (at fixed SNR)
    c1 = gaussian_channel_capacity(1000.0, 1.0, 1.0)   # SNR=1 → W log₂(2) = W
    c2 = gaussian_channel_capacity(2000.0, 1.0, 1.0)
    assert abs(c2 - 2 * c1) < 1e-6


def test_example_coding_theorem() -> None:
    # rate below capacity → reliable communication possible
    params = CodingParameters(rate=0.8, channel_capacity=1.0)
    assert params.reliable_communication_possible()
    over = CodingParameters(rate=1.1, channel_capacity=1.0)
    assert not over.reliable_communication_possible()


def test_example_huffman_efficiency() -> None:
    # a simple two-symbol code with probabilities 0.5, 0.5 and 1-bit codes
    code = HuffmanCode(
        symbol_probs={"A": 0.5, "B": 0.5},
        code_words={"A": "0", "B": "1"},
    )
    assert abs(code.average_length() - 1.0) < 1e-9
    assert abs(code.efficiency() - 1.0) < 1e-9   # perfectly efficient


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Markov source stationarity proof / power-iteration algorithm — linear algebra; not the paper's conceptual core
# uncovered: telegraph channel difference-equation for capacity (§1 characteristic equation) — mechanical computation, adds no insight
# uncovered: continuous source differential entropy and rate-distortion (Part III §20–23) — requires integral calculus formalisation
# uncovered: semantic aspects of communication — paper explicitly declares them "irrelevant to the engineering problem"
# uncovered: PCM/PPM bandwidth-for-noise-ratio tradeoff (introduction motivation) — application context, not a new concept
