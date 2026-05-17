"""
O'Keefe & Dostrovsky (1971) — "The hippocampus as a spatial map:
Preliminary evidence from unit activity in the freely-moving rat"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Key claim: hippocampal pyramidal cells fire selectively when the animal occupies a
specific region of its environment, implying the hippocampus encodes a cognitive
spatial map rather than merely relaying sensory signals. Eight of 76 recorded units
showed clear location-specific firing ("place units"); two additional units responded
to combinations of place and sensory stimulation.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ── Spatial environment ────────────────────────────────────────────────────────

@dataclass
class Environment:
    """The experimental platform — a rectangular table top on which the rat moved
    freely.  The paper used a small, bounded surface; here we parameterize it so
    the same representation handles different arena sizes."""
    width:  float   # metres; paper arena was roughly 30 × 30 cm
    height: float

    def contains(self, x: float, y: float) -> bool:
        return 0.0 <= x <= self.width and 0.0 <= y <= self.height


@dataclass
class Position:
    """Instantaneous location of the animal's head, recorded continuously.
    The paper tracked position by observing the rat directly; here we use (x, y)
    coordinates in the same frame as the Environment."""
    x: float   # metres from origin corner
    y: float


# ── Place field ────────────────────────────────────────────────────────────────

@dataclass
class PlaceField:
    """The sub-region of the environment within which a given cell fires above
    baseline — the paper's central empirical finding (Results, cells #1–#8).

    The paper described fields informally as 'specific locations'; later work
    quantified them as roughly Gaussian in 2-D.  We use a circular Gaussian here
    as the simplest faithful model."""
    centre:     Position   # paper: preferred location, or 'place'
    sigma:      float      # spatial spread (metres); inferred from firing profiles
    peak_rate:  float      # maximum firing rate (spikes/s) at field centre
    baseline:   float = 0.2  # background rate outside the field (spikes/s)

    def firing_rate(self, pos: Position) -> float:
        """Expected firing rate at position *pos* (spikes/s).

        Models the Gaussian spatial tuning curve implied by the data.
        Not stated as a formula in the paper — the paper reports raw spike counts
        per location — but consistent with the figures."""
        d2 = (pos.x - self.centre.x) ** 2 + (pos.y - self.centre.y) ** 2
        return self.baseline + self.peak_rate * math.exp(-d2 / (2 * self.sigma ** 2))

    def is_in_field(self, pos: Position, threshold_sigma: float = 2.0) -> bool:
        """Heuristic boundary: within *threshold_sigma* standard deviations of centre.
        The paper used a qualitative criterion (cell 'fires in that region')."""
        d = math.sqrt((pos.x - self.centre.x) ** 2 + (pos.y - self.centre.y) ** 2)
        return d <= threshold_sigma * self.sigma


# ── Place cell (unit) ──────────────────────────────────────────────────────────

@dataclass
class PlaceCell:
    """A single recorded hippocampal CA1 pyramidal unit with location-specific firing.

    The paper distinguished 'place units' (firing driven primarily by location) from
    'sensory units' (driven by specific stimuli) and unresponsive units.  This class
    models the pure place type."""
    unit_id:     str         # e.g. 'cell_1' — paper labels cells by number
    place_field: PlaceField  # the cell's preferred region
    cell_type:   str = "pyramidal"  # paper: recorded from pyramidal cell layer of CA1

    def spike_count(self, trajectory: Sequence[Position], dt: float) -> list[int]:
        """Simulated spike count at each position sample along a trajectory.

        *dt* is the sample interval (seconds).  Spikes are Poisson-distributed
        around the expected rate — consistent with the stochastic firing observed
        in the paper.  The paper reported actual spike counts recorded on tape."""
        rng = np.random.default_rng(seed=0)
        counts: list[int] = []
        for pos in trajectory:
            rate = self.place_field.firing_rate(pos)
            counts.append(int(rng.poisson(rate * dt)))
        return counts


# ── Spatial map as a population ────────────────────────────────────────────────

@dataclass
class SpatialMap:
    """The paper's core hypothesis: the hippocampus contains a map-like representation
    of the environment encoded in the population of place cells.

    A location can be decoded from which cells are active — the 'population vector'
    decoding used in later work (Tolman 1948 called this a 'cognitive map';
    O'Keefe & Dostrovsky provide the first single-unit neural evidence for it)."""
    cells:       list[PlaceCell]
    environment: Environment

    def active_cells(self, pos: Position, threshold: float = 1.0) -> list[PlaceCell]:
        """Cells firing above *threshold* spikes/s at *pos* — the 'active ensemble'
        encoding that location.  The paper found each location activates only a small
        subset of recorded cells."""
        return [c for c in self.cells
                if c.place_field.firing_rate(pos) >= threshold]

    def population_vector(self, pos: Position) -> np.ndarray:
        """Rate vector across all cells at position *pos*.

        Shape: (n_cells,).  Later population-vector decoding work (Wilson & McNaughton
        1993) showed that this vector uniquely identifies location, confirming the map
        hypothesis latent in this 1971 paper."""
        rates = np.array([c.place_field.firing_rate(pos) for c in self.cells])
        return rates

    def decode_position(self, pop_vec: np.ndarray) -> Position:
        """Centre-of-mass decoder: weighted average of field centres.

        Weights are the firing rates in *pop_vec*.  Demonstrates that field-centre
        information distributed across the population is sufficient to recover
        location — the paper implies this without stating it as an algorithm."""
        total = float(pop_vec.sum()) or 1.0
        x = float(np.dot(pop_vec, [c.place_field.centre.x for c in self.cells])) / total
        y = float(np.dot(pop_vec, [c.place_field.centre.y for c in self.cells])) / total
        return Position(x=x, y=y)


# ── Sensory vs. place distinction ─────────────────────────────────────────────

class UnitType:
    """The paper's informal taxonomy of recorded hippocampal units (Results section).

    Of 76 units recorded across multiple rats, the paper classified them as:
      PLACE    — fires in a specific location regardless of sensory details
      SENSORY  — fires to a specific stimulus (light, touch, smell) at any location
      UNRESPONSIVE — no consistent relationship to behaviour or location

    This distinction is the paper's main argument: place units cannot be explained
    by any single sensory modality, so hippocampus must encode something more abstract."""
    PLACE:        str = "place"         # 8 cells in paper
    SENSORY:      str = "sensory"       # 2 cells showing combined place+sensory
    UNRESPONSIVE: str = "unresponsive"  # majority of 76 recorded units


@dataclass
class RecordedUnit:
    """One electrode recording from the paper's multi-unit survey.

    Paper used tetrode-like microwire electrodes lowered into dorsal hippocampus
    of freely-moving rats; spike waveforms discriminated offline."""
    unit_id:   str
    unit_type: str            # one of UnitType.*
    place_field: PlaceField | None = None   # None for SENSORY / UNRESPONSIVE units
    sensory_modality: str | None = None     # e.g. 'light', 'touch' for SENSORY units


# ── Trajectory and recording session ──────────────────────────────────────────

@dataclass
class RecordingSession:
    """A single experimental session: rat explores the arena while spikes are recorded.

    The paper's recordings were from freely-moving rats on the table; position was
    tracked by the experimenter and correlated offline with spike data."""
    rat_id:       str
    unit:         PlaceCell
    trajectory:   list[Position] = field(default_factory=list)
    spike_times:  list[float]    = field(default_factory=list)   # seconds
    dt:           float          = 0.02                           # 20 ms bin

    def add_position(self, pos: Position) -> None:
        """Append one position sample (called at rate 1/dt)."""
        self.trajectory.append(pos)

    def rate_map(self, bins: int = 20) -> np.ndarray:
        """Firing rate as a 2-D spatial histogram over the arena.

        The paper's figures show this as a spatial plot with firing locations
        marked — the rate_map is the discretised version of that figure."""
        env = Environment(width=0.3, height=0.3)
        occupancy = np.zeros((bins, bins))
        spikes    = np.zeros((bins, bins))
        for t, pos in enumerate(self.trajectory):
            xi = min(int(pos.x / env.width  * bins), bins - 1)
            yi = min(int(pos.y / env.height * bins), bins - 1)
            occupancy[yi, xi] += self.dt
            rate = self.unit.place_field.firing_rate(pos)
            spikes[yi, xi] += rate * self.dt
        # avoid division by zero in unvisited bins
        mask = occupancy > 0
        rate_map = np.zeros((bins, bins))
        rate_map[mask] = spikes[mask] / occupancy[mask]
        return rate_map


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_place_field_selectivity() -> None:
    """A place cell fires strongly at its preferred location and falls to baseline
    elsewhere — the core observation reported for each of the 8 place units."""
    centre = Position(x=0.15, y=0.15)
    field  = PlaceField(centre=centre, sigma=0.05, peak_rate=20.0)

    at_centre = field.firing_rate(Position(x=0.15, y=0.15))
    at_edge   = field.firing_rate(Position(x=0.30, y=0.30))

    assert at_centre > 10.0, "should fire strongly at field centre"
    assert at_edge   < 1.0,  "should be near baseline far from field"


def test_example_population_decoding() -> None:
    """A population of place cells with non-overlapping fields can recover position
    via centre-of-mass decoding — implicit in the map hypothesis."""
    env = Environment(width=0.3, height=0.3)
    cells = [
        PlaceCell("cell_1", PlaceField(Position(0.05, 0.05), 0.04, 15.0)),
        PlaceCell("cell_2", PlaceField(Position(0.15, 0.15), 0.04, 15.0)),
        PlaceCell("cell_3", PlaceField(Position(0.25, 0.25), 0.04, 15.0)),
    ]
    smap = SpatialMap(cells=cells, environment=env)

    true_pos = Position(x=0.15, y=0.15)
    pop_vec  = smap.population_vector(true_pos)
    decoded  = smap.decode_position(pop_vec)

    assert abs(decoded.x - true_pos.x) < 0.03
    assert abs(decoded.y - true_pos.y) < 0.03


def test_example_active_ensemble_is_sparse() -> None:
    """At any given location, only a small fraction of cells are active — the paper
    observed that most recorded units were unresponsive to location (66+ of 76 units)."""
    env = Environment(width=0.3, height=0.3)
    # 10 cells with non-overlapping fields spread across the arena
    cells = [
        PlaceCell(f"cell_{i}", PlaceField(Position(0.03 + i * 0.03, 0.15), 0.02, 12.0))
        for i in range(10)
    ]
    smap = SpatialMap(cells=cells, environment=env)

    pos = Position(x=0.06, y=0.15)   # near cell_1's field
    active = smap.active_cells(pos, threshold=2.0)

    assert len(active) < len(cells) // 2, "only a sparse subset should be active"


def test_example_rate_map_shape() -> None:
    """The rate map produced from a recording session has a hot-spot matching the
    place field — analogous to the spatial firing plots shown in the paper."""
    field = PlaceField(centre=Position(0.15, 0.15), sigma=0.04, peak_rate=18.0)
    cell  = PlaceCell("cell_1", field)
    session = RecordingSession(rat_id="rat_A", unit=cell)

    rng = np.random.default_rng(42)
    for _ in range(500):
        x = float(rng.uniform(0, 0.3))
        y = float(rng.uniform(0, 0.3))
        session.add_position(Position(x, y))

    rate_map = session.rate_map(bins=10)
    assert rate_map.shape == (10, 10)
    assert rate_map.max() > 0.0


def test_example_unit_taxonomy() -> None:
    """Illustrates the paper's three-way classification of recorded hippocampal units."""
    place_unit = RecordedUnit(
        unit_id="unit_03",
        unit_type=UnitType.PLACE,
        place_field=PlaceField(Position(0.10, 0.10), 0.05, 16.0),
    )
    sensory_unit = RecordedUnit(
        unit_id="unit_47",
        unit_type=UnitType.SENSORY,
        sensory_modality="light",
    )
    unresponsive = RecordedUnit(
        unit_id="unit_21",
        unit_type=UnitType.UNRESPONSIVE,
    )

    assert place_unit.place_field is not None
    assert sensory_unit.place_field is None
    assert unresponsive.sensory_modality is None


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: electrode implantation and spike discrimination — surgical and signal-
#            processing details that are procedural, not conceptual
# uncovered: theta-phase coupling — not discussed in this 1971 paper; emerged later
#            (O'Keefe & Recce 1993)
# uncovered: remapping (environment-dependent field reorganisation) — not observed
#            in this short paper; requires cross-environment comparisons
# uncovered: Gaussian field shape as a mathematical proof — the paper provides
#            qualitative figures, not a parametric model; code formalises beyond paper
# uncovered: inter-rat variability in field locations — paper notes fields are
#            idiosyncratic per rat but doesn't quantify; no code adds insight here
