"""
Wilson & McNaughton (1994) — "Reactivation of Hippocampal Ensemble Memories During Sleep"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

import numpy as np

# ── Experimental phases ────────────────────────────────────────────────────────

class Phase(Enum):
    PRE  = auto()   # paper: pre-behavioral sleep, ~20 min before RUN
    RUN  = auto()   # paper: active spatial behavior (foraging or working memory task)
    POST = auto()   # paper: post-behavioral sleep, ~20 min after RUN


# ── Place field and cell identity ─────────────────────────────────────────────

@dataclass
class PlaceField:
    """Spatial firing selectivity of a single CA1 pyramidal cell.

    Each cell fires maximally at its 'place field' — the preferred location in
    the recording apparatus. Paper: O'Keefe & Dostrovsky 1971, cited in ref. 10.
    """
    peak_x: float                   # cm, x-coordinate of firing rate maximum
    peak_y: float                   # cm, y-coordinate of firing rate maximum
    peak_rate: float                 # Hz, maximum firing rate at preferred location
    has_spatial_firing: bool = True  # True for principal (pyramidal) cells with place fields


@dataclass
class Neuron:
    """Single CA1 pyramidal cell recorded via multielectrode array.

    Paper records 50–100 cells simultaneously per session (ref. 4).
    Interneurons were excluded on the basis of wave shape, firing rate,
    and spike interval characteristics (ref. 8).
    """
    cell_id:     int
    probe_id:    int                 # electrode probe; pairs from same probe excluded (ref. 10)
    place_field: PlaceField | None   # None for non-spatial or silent cells


# ── Spike train representation ────────────────────────────────────────────────

@dataclass
class SpikeTrain:
    """Discrete spike times for one neuron during one experimental phase."""
    neuron:    Neuron
    phase:     Phase
    times_ms:  np.ndarray           # shape (n_spikes,), dtype float64, milliseconds

    def firing_rate(self) -> float:
        """Mean firing rate in Hz over the recorded phase (~20 min = 1,200,000 ms)."""
        duration_s = (self.times_ms[-1] - self.times_ms[0]) / 1000.0 if len(self.times_ms) > 1 else 1.0
        return len(self.times_ms) / duration_s


# ── Cross-correlation ─────────────────────────────────────────────────────────

class CrossCorrelation(NamedTuple):
    """Normalized spike-train cross-correlation for a cell pair in one phase.

    Paper uses ±100 ms window, 10 ms bins (ref. 8).
    Normalization is by spike counts per Perkel, Gerstein & Moore 1967 (ref. 8).
    """
    cell_a_id:   int
    cell_b_id:   int
    phase:       Phase
    lag_bins:    np.ndarray   # shape (n_bins,), lag in ms
    counts:      np.ndarray   # shape (n_bins,), normalized spike-pair counts

    def central_peak(self, window_ms: float = 100.0) -> float:
        """Mean correlation within ±window_ms — the key summary statistic.

        The paper compares PRE vs POST central peaks (Fig. 2) to detect
        experience-dependent changes in co-activity.
        """
        mask = np.abs(self.lag_bins) <= window_ms
        return float(np.mean(self.counts[mask]))


def compute_cross_correlation(
    train_a: SpikeTrain,
    train_b: SpikeTrain,
    max_lag_ms: float = 100.0,
    bin_ms:     float = 10.0,
) -> CrossCorrelation:
    """Compute normalized spike-train cross-correlation histogram.

    Paper: correlations computed for ALL pairs of principal cells in the
    session (Fig. 3), then sorted by place-field overlap.
    """
    n_bins = int(2 * max_lag_ms / bin_ms) + 1
    lags   = np.linspace(-max_lag_ms, max_lag_ms, n_bins)
    counts = np.zeros(n_bins)

    # Pseudocode — actual computation would iterate over spike pairs:
    # for t_a in train_a.times_ms:
    #     for t_b in train_b.times_ms:
    #         lag = t_b - t_a
    #         if abs(lag) <= max_lag_ms:
    #             bin_idx = round((lag + max_lag_ms) / bin_ms)
    #             counts[bin_idx] += 1
    # normalize by geometric mean of spike counts (Perkel et al. 1967)
    norm = math.sqrt(len(train_a.times_ms) * len(train_b.times_ms)) or 1.0
    counts /= norm

    return CrossCorrelation(
        cell_a_id=train_a.neuron.cell_id,
        cell_b_id=train_b.neuron.cell_id,
        phase=train_a.phase,
        lag_bins=lags,
        counts=counts,
    )


# ── Place-field overlap ───────────────────────────────────────────────────────

OVERLAP_DISTANCE_THRESHOLD_CM: float = 16.0
# Paper: distance between peak firing locations < 16 cm (~average place field diameter)
# is the criterion for "overlapping" cell pairs (ref. 10).


def place_field_overlap(a: Neuron, b: Neuron) -> bool:
    """True if the two cells' place fields overlap by the paper's criterion.

    Pairs from the same probe are excluded regardless (ref. 10).
    """
    if a.probe_id == b.probe_id:
        return False
    if a.place_field is None or b.place_field is None:
        return False
    if not (a.place_field.has_spatial_firing and b.place_field.has_spatial_firing):
        return False
    dist = math.hypot(
        a.place_field.peak_x - b.place_field.peak_x,
        a.place_field.peak_y - b.place_field.peak_y,
    )
    return dist < OVERLAP_DISTANCE_THRESHOLD_CM


# ── Cell pair and correlation change ─────────────────────────────────────────

@dataclass
class CellPair:
    """A pair of simultaneously recorded CA1 pyramidal cells."""
    neuron_a:   Neuron
    neuron_b:   Neuron
    overlapping: bool   # paper: sorted by spatial overlap to test reactivation hypothesis

    # Cross-correlations across phases (populated after recording)
    xcorr: dict[Phase, CrossCorrelation] = field(default_factory=dict)

    def correlation_change(self) -> float:
        """POST minus PRE central-peak correlation.

        Paper's key result: overlapping pairs show significant increase
        from PRE to POST; non-overlapping pairs do not (Fig. 3).
        """
        if Phase.PRE not in self.xcorr or Phase.POST not in self.xcorr:
            return float("nan")
        return self.xcorr[Phase.POST].central_peak() - self.xcorr[Phase.PRE].central_peak()


# ── Reactivation hypothesis ───────────────────────────────────────────────────

@dataclass
class ReactivationResult:
    """Summary of whether sleep reactivation was detected for a session.

    The paper's inference: if cell pairs that were coactive during RUN
    (overlapping place fields) show elevated POST vs PRE correlations, the
    hippocampal ensemble memory of the waking experience is being replayed
    during sleep — consistent with memory consolidation via hippocampo-
    neocortical transfer.
    """
    overlapping_pairs:     list[CellPair]   # coactive during RUN; should show POST increase
    non_overlapping_pairs: list[CellPair]   # active but not coactive; should be unchanged

    def mean_delta_overlapping(self) -> float:
        deltas = [p.correlation_change() for p in self.overlapping_pairs
                  if not math.isnan(p.correlation_change())]
        return float(np.mean(deltas)) if deltas else float("nan")

    def mean_delta_non_overlapping(self) -> float:
        deltas = [p.correlation_change() for p in self.non_overlapping_pairs
                  if not math.isnan(p.correlation_change())]
        return float(np.mean(deltas)) if deltas else float("nan")

    def reactivation_detected(self) -> bool:
        """True when overlapping pairs have a larger POST-PRE delta.

        The paper reports significant (p < 0.01) positive delta for
        overlapping pairs across all three rats (Fig. 3, ref. 11).
        """
        return self.mean_delta_overlapping() > self.mean_delta_non_overlapping()


# ── Ripple-gated reactivation ─────────────────────────────────────────────────

@dataclass
class SharpWaveRipple:
    """High-frequency burst (100–300 Hz) during slow-wave sleep.

    Paper (ref. 14): co-activity among overlapping cell pairs is
    selectively elevated *during* ripple events compared to non-ripple
    periods of POST sleep, implicating SPW ripples as the reactivation
    trigger. Ripple duration ~74 ms, inter-burst interval ~1.7 s.
    """
    onset_ms:    float   # ms into POST phase
    duration_ms: float   # ms; mean ~74 ms (ref. 9)
    frequency_hz: float  # 100–300 Hz band (ref. 9)


def ripple_correlation(
    pair:       CellPair,
    ripples:    list[SharpWaveRipple],
    post_train: dict[int, SpikeTrain],
    window_ms:  float = 100.0,
) -> tuple[float, float]:
    """Return (during_ripple_corr, outside_ripple_corr) for an overlapping pair.

    Paper ref. 14 values for rat 1: 0.017 ± 0.003 (ripple) vs 0.005 ± 0.003
    (non-ripple), p < 0.01.
    """
    # Stub: full implementation would gate spike times to ripple windows
    during  = float("nan")
    outside = float("nan")
    return during, outside


# ── Exponential decay of reactivation ────────────────────────────────────────

def reactivation_decay(
    t_min:        float,
    initial_delta: float,
    baseline:     float,
    tau_min:      float,
) -> float:
    """Correlation elevation decays exponentially after RUN.

    Paper (ref. 12): time constant ~12 min estimated by splitting POST
    into two 5-min bins plus the PRE baseline as the asymptote.
    Individual rat time constants: 15, 9, 13 min.
    """
    # paper: delta(t) = initial_delta * exp(-t / tau) + baseline
    return initial_delta * math.exp(-t_min / tau_min) + baseline


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_overlapping_pairs_show_post_increase() -> None:
    """Illustrates the core result: overlapping cell pairs have elevated POST correlation."""
    pf_close_a = PlaceField(peak_x=10.0, peak_y=10.0, peak_rate=8.0)
    pf_close_b = PlaceField(peak_x=18.0, peak_y=10.0, peak_rate=7.0)  # <16 cm apart
    cell_a = Neuron(cell_id=0, probe_id=0, place_field=pf_close_a)
    cell_b = Neuron(cell_id=1, probe_id=1, place_field=pf_close_b)

    overlapping = place_field_overlap(cell_a, cell_b)
    assert overlapping, "8 cm apart should be overlapping"

    # Simulate: PRE correlation is low, POST correlation is elevated after RUN
    lags = np.linspace(-100, 100, 21)
    pre_counts  = np.full(21, 0.005)
    post_counts = np.full(21, 0.020)  # elevated ~4x, per ref. 14 ripple values

    pair = CellPair(neuron_a=cell_a, neuron_b=cell_b, overlapping=True)
    pair.xcorr[Phase.PRE]  = CrossCorrelation(0, 1, Phase.PRE,  lags, pre_counts)
    pair.xcorr[Phase.POST] = CrossCorrelation(0, 1, Phase.POST, lags, post_counts)

    assert pair.correlation_change() > 0, "POST > PRE for overlapping pair"


def test_example_non_overlapping_pairs_unchanged() -> None:
    """Non-overlapping pairs show no systematic POST increase (paper Fig. 3)."""
    pf_far_a = PlaceField(peak_x=0.0,  peak_y=0.0,  peak_rate=6.0)
    pf_far_b = PlaceField(peak_x=50.0, peak_y=50.0, peak_rate=5.0)  # >16 cm apart
    cell_a = Neuron(cell_id=2, probe_id=0, place_field=pf_far_a)
    cell_b = Neuron(cell_id=3, probe_id=1, place_field=pf_far_b)

    assert not place_field_overlap(cell_a, cell_b)

    lags   = np.linspace(-100, 100, 21)
    counts = np.full(21, 0.005)
    pair   = CellPair(neuron_a=cell_a, neuron_b=cell_b, overlapping=False)
    pair.xcorr[Phase.PRE]  = CrossCorrelation(2, 3, Phase.PRE,  lags, counts.copy())
    pair.xcorr[Phase.POST] = CrossCorrelation(2, 3, Phase.POST, lags, counts.copy())

    assert pair.correlation_change() == 0.0


def test_example_reactivation_result() -> None:
    """ReactivationResult aggregates overlapping vs non-overlapping deltas."""
    lags = np.linspace(-100, 100, 21)

    def make_pair(cid_a: int, cid_b: int, pre_val: float, post_val: float, over: bool) -> CellPair:
        pf = PlaceField(0.0, 0.0, 5.0)
        a  = Neuron(cid_a, 0, pf)
        b  = Neuron(cid_b, 1, pf if over else PlaceField(100.0, 100.0, 5.0))
        p  = CellPair(a, b, overlapping=over)
        p.xcorr[Phase.PRE]  = CrossCorrelation(cid_a, cid_b, Phase.PRE,  lags, np.full(21, pre_val))
        p.xcorr[Phase.POST] = CrossCorrelation(cid_a, cid_b, Phase.POST, lags, np.full(21, post_val))
        return p

    result = ReactivationResult(
        overlapping_pairs=[make_pair(0, 1, 0.005, 0.017, over=True)],
        non_overlapping_pairs=[make_pair(2, 3, 0.005, 0.005, over=False)],
    )
    assert result.reactivation_detected()


def test_example_exponential_decay() -> None:
    """Correlation elevation decays with ~12 min time constant (paper ref. 12)."""
    tau      = 12.0   # mean across rats
    initial  = 0.015  # approximate elevation above baseline
    baseline = 0.005
    t0   = reactivation_decay(0.0,  initial, baseline, tau)
    t12  = reactivation_decay(12.0, initial, baseline, tau)
    t_inf = reactivation_decay(1e6,  initial, baseline, tau)
    assert t0   > t12  > t_inf
    assert abs(t12 - (initial / math.e + baseline)) < 1e-9
    assert abs(t_inf - baseline) < 1e-6


def test_example_same_probe_excluded() -> None:
    """Cell pairs from the same electrode probe are excluded from analysis (ref. 10)."""
    pf = PlaceField(10.0, 10.0, 8.0)
    a  = Neuron(0, probe_id=2, place_field=pf)
    b  = Neuron(1, probe_id=2, place_field=pf)  # same probe
    assert not place_field_overlap(a, b)


def test_example_sharp_wave_ripple_gating() -> None:
    """SPW ripples during POST sleep gate elevated co-activity (paper ref. 14)."""
    ripple = SharpWaveRipple(onset_ms=5000.0, duration_ms=74.0, frequency_hz=200.0)
    assert 100.0 <= ripple.frequency_hz <= 300.0   # 100–300 Hz band (ref. 9)
    assert ripple.duration_ms < 200.0               # brief bursts, mean 74 ms


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: behavioral task details — foraging box vs X-shaped working-memory track (ref. 7) — task design not the paper's conceptual contribution
# uncovered: theta rhythm modulation — 6–9 Hz EEG during RUN (ref. 9) — requires signal-processing pipeline not central to the reactivation claim
# uncovered: connectivity matrix visualization — Fig. 4 circle diagram — pure visualization artifact, not a data structure
# uncovered: REM vs NREM distinction — POST sleep was predominantly slow-wave with SPW/ripples, little REM (ref. 9) — contrast with Karni et al. REM paper (same issue)
# uncovered: population size scaling — interactions grow as n² with ensemble size — mentioned in text but not modeled
# uncovered: CA3 vs CA1 connectivity — the paper argues CA3 intrinsic connectivity likely drives CA1 co-activity — circuit-level inference, not modeled
# uncovered: statistical significance testing — Wilcoxon / t-tests on correlation deltas — statistical machinery rather than conceptual contribution
