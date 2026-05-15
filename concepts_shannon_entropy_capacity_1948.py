"""
Claude Shannon (1948) — "A Mathematical Theory of Communication"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


# ── Communication System Model ────────────────────────────────────────────────

@dataclass
class CommunicationSystem:
    """
    Shannon's five-component system (§1, Fig. 1).
    Information source → Transmitter → Channel → Receiver → Destination.
    Noise source acts on the channel signal.
    """
    source_description:      str   # e.g. "English text", "voice waveform"
    channel_bandwidth_hz:    float # W — channel bandwidth in Hertz
    channel_noise_power:     float # N — noise power
    signal_power:            float # S — signal power


# ── Information Measure ───────────────────────────────────────────────────────

def self_information(p: float, base: float = 2.0) -> float:
    """
    Information content of a single event with probability p (§1).
    Shannon follows Hartley: uses logarithmic measure.
    Base 2 → bits; base e → natural units (nats); base 10 → decimal digits.
    """
    if p <= 0.0:
        return float("inf")
    return -math.log(p, base)


def entropy(probs: list[float], base: float = 2.0) -> float:
    """
    Shannon entropy H(X) = -Σ p_i log p_i  (§2, eq. 1).
    paper: 'measure of information', 'H' — units are bits when base=2.
    Requirement: probs sum to 1.0, all values ≥ 0.
    """
    return sum(-p * math.log(p, base) for p in probs if p > 0)


def joint_entropy(joint: list[list[float]], base: float = 2.0) -> float:
    """
    H(X, Y) = -Σ_{x,y} p(x,y) log p(x,y)  (§6, eq. 14).
    Accepts 2-D probability table as list-of-rows.
    """
    h = 0.0
    for row in joint:
        for p in row:
            if p > 0:
                h -= p * math.log(p, base)
    return h


def conditional_entropy(joint: list[list[float]], base: float = 2.0) -> float:
    """
    H_x(Y) = H(X,Y) - H(X)  (§6, eq. 15).
    paper: 'equivocation' H_y(X) — uncertainty of X given Y; measures noise impact.
    """
    marginal_x = [sum(row) for row in joint]
    return joint_entropy(joint, base) - entropy(marginal_x, base)


def mutual_information(joint: list[list[float]], base: float = 2.0) -> float:
    """
    I(X;Y) = H(X) - H_y(X)  (§10).
    Rate of actual information transmission; equals H(X) - equivocation.
    """
    marginal_x = [sum(row)          for row  in joint]
    marginal_y = [sum(row[j] for row in joint) for j in range(len(joint[0]))]
    return entropy(marginal_x, base) + entropy(marginal_y, base) - joint_entropy(joint, base)


# ── Discrete Noiseless Channel ────────────────────────────────────────────────

@dataclass
class DiscreteSource:
    """
    A discrete Markov information source (§3).
    States: finite set; from each state, symbols emitted with given probabilities.
    paper: 'ergodic source' — stationary, irreducible Markov chain.
    """
    states:      list[str]
    transitions: dict[str, list[tuple[str, float]]]   # state -> [(next_state, prob)]
    symbol_map:  dict[str, str]                        # state -> emitted symbol

    def stationary_distribution(self) -> dict[str, float]:
        """
        Long-run fraction of time in each state (§3, Theorem 3).
        Full eigenvector computation omitted; returns stub.
        """
        # pseudocode: solve π P = π with Σπ_i = 1
        return {s: 1.0 / len(self.states) for s in self.states}   # uniform stub


def source_entropy_rate(source: DiscreteSource) -> float:
    """
    H = -Σ_i Σ_j p_i p_{ij} log p_{ij}  (§3, eq. 8).
    Entropy per symbol; fundamental limit on lossless compression.
    """
    ...   # pseudocode: sum over stationary dist × transition log-probs
    return 0.0   # stub


@dataclass
class DiscreteChannel:
    """
    A discrete memoryless channel (DMC) with input alphabet X and output alphabet Y (§7).
    paper: 'channel matrix' p(j|i) — conditional probability of output j given input i.
    """
    input_symbols:  list[str]
    output_symbols: list[str]
    transition: list[list[float]]   # shape [|X|][|Y|]; p(y_j | x_i)


def channel_capacity_discrete(channel: DiscreteChannel) -> float:
    """
    C = max_{p(x)} I(X;Y)  (§7, eq. 17).
    Maximized over all input distributions; units are bits/symbol.
    Full optimization not implemented; returns 0 as stub.
    """
    ...   # pseudocode: gradient ascent or Blahut–Arimoto on I(X;Y)
    return 0.0


# ── Noiseless Coding Theorem ──────────────────────────────────────────────────

def min_avg_code_length(probs: list[float]) -> float:
    """
    Shannon's noiseless coding theorem (§9, Theorem 9):
    average code length L ≥ H(source); Huffman achieves H ≤ L < H + 1.
    This returns the theoretical lower bound H.
    """
    return entropy(probs)


# ── Continuous Channel and Gaussian Noise ────────────────────────────────────

def differential_entropy_gaussian(variance: float) -> float:
    """
    h(X) = (1/2) log(2πe σ²)  for X ~ N(0, σ²)  (§20, eq. 22).
    Differential entropy of a continuous Gaussian source; units: bits.
    """
    return 0.5 * math.log2(2 * math.pi * math.e * variance)


def channel_capacity_awgn(bandwidth_hz: float, snr: float) -> float:
    """
    C = W log₂(1 + S/N)  (§25, Theorem 17 — Shannon–Hartley law).
    paper: W = bandwidth, S = signal power, N = noise power.
    Units: bits per second.
    """
    return bandwidth_hz * math.log2(1.0 + snr)


def bandwidth_power_tradeoff(
    target_rate_bps: float,
    bandwidth_hz: float,
    noise_power: float,
) -> float:
    """
    Minimum signal power S needed to achieve target_rate_bps over a band of
    bandwidth_hz Hz with noise power N (§25 discussion).
    Derived from the Shannon–Hartley law: S = N(2^(C/W) - 1).
    """
    return float(noise_power * (2.0 ** (target_rate_bps / bandwidth_hz) - 1.0))


# ── Redundancy and Efficient Coding ──────────────────────────────────────────

def redundancy(probs: list[float], alphabet_size: int) -> float:
    """
    Relative redundancy D = 1 - H / H_max  (§7).
    H_max = log₂(alphabet_size) for a uniform source.
    paper: 'redundancy' — fraction of capacity used to convey no new information.
    """
    h_max = math.log2(alphabet_size)
    if h_max == 0:
        return 0.0
    return 1.0 - entropy(probs) / h_max


# ── Fundamental Limits Summary ────────────────────────────────────────────────

@dataclass
class FundamentalLimits:
    """
    Capsule of Shannon's three major theorems.
    paper §9 (noiseless), §11 (channel coding), §25 (continuous channel).
    """
    source_entropy_bits_per_symbol: float
    channel_capacity_bits_per_use:  float

    def can_transmit_reliably(self) -> bool:
        """
        Shannon's channel coding theorem: reliable communication is possible
        iff the source rate ≤ channel capacity.  (§11, Theorem 11.)
        """
        return self.source_entropy_bits_per_symbol <= self.channel_capacity_bits_per_use


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_entropy_fair_coin() -> None:
    # H of a fair coin = 1 bit; maximum for binary source.
    h = entropy([0.5, 0.5])
    assert abs(h - 1.0) < 1e-9

def test_example_entropy_biased_coin() -> None:
    # Biased coin has entropy < 1 bit.
    h = entropy([0.9, 0.1])
    assert h < 1.0

def test_example_self_information() -> None:
    # Event with probability 1/8 carries 3 bits of information.
    assert abs(self_information(1 / 8) - 3.0) < 1e-9

def test_example_channel_capacity_awgn() -> None:
    # Classic: 3 kHz voice channel, SNR=1000 → ~30 kbps capacity.
    c = channel_capacity_awgn(bandwidth_hz=3000.0, snr=1000.0)
    assert c > 29000 and c < 31000

def test_example_redundancy_english() -> None:
    # Shannon estimated English has redundancy ~50%: modelled with skewed probs.
    # Here we just verify the formula returns a value in [0, 1].
    probs = [0.5, 0.3, 0.15, 0.05]
    r = redundancy(probs, alphabet_size=len(probs))
    assert 0.0 <= r <= 1.0

def test_example_bandwidth_power_tradeoff() -> None:
    # Doubling bandwidth roughly halves required power for fixed rate.
    n = 1.0
    p1 = bandwidth_power_tradeoff(1000.0, 1000.0, n)
    p2 = bandwidth_power_tradeoff(1000.0, 2000.0, n)
    assert p2 < p1

def test_example_fundamental_limits() -> None:
    # Source rate 0.8 bps ≤ capacity 1.0 bps → reliable communication possible.
    limits = FundamentalLimits(0.8, 1.0)
    assert limits.can_transmit_reliably()
    limits2 = FundamentalLimits(1.5, 1.0)
    assert not limits2.can_transmit_reliably()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Fano inequality — relates equivocation to error probability; proof is analytic
# uncovered: Rate-distortion theory — not in 1948 paper; appears in Shannon 1959
# uncovered: Continuous source coding (§19–21) — integral expressions over densities; stubs adequate
# uncovered: Sampling theorem (Nyquist–Shannon) — present in §13 but largely references Nyquist
# uncovered: Blahut–Arimoto algorithm — iterative capacity computation; post-paper work
