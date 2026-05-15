"""
Plantec, Hamon, Etcheverry, Chan, Oudeyer & Moulin-Frier (2025) —
"Flow-Lenia: Emergent evolutionary dynamics in mass conservative continuous cellular automata"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

# ── Evolutionary activity framework (§Measuring Evolutionary Activity) ────────

@dataclass
class Species:
    """
    A unique point in parameter space Θ = R^{|K|} (kernel weighting vector).
    Two parameter sets with any difference are distinct species — coarse-grained
    identity regardless of phenotypic similarity. Paper notes this as a limitation (§disc).
    """
    param_id:   int          # unique integer label for this parameter set
    params:     list[float]  # h vector: per-kernel weights
    birth_step: int          # time step when this parameter set first appeared

@dataclass
class SpeciesRecord:
    """
    Time series of mass associated with one species, used to compute activity.
    M(p, t) = Σ_{x∈L} A^t_Σ(x) · [P^t(x) = p]
    """
    species:      Species
    mass_history: list[float]    # M(p,t) for each recorded time step
    alive_steps:  list[bool]     # p ∈ P^t at each step

def count_based_activity(record: SpeciesRecord) -> float:
    """
    Count-based evolutionary activity EA^C (Bedau & Droop 2012, eq. a^C in paper).
    a^C_p(t) = (a^C_p(t-1) + M(p,t)) · [p ∈ P^t]

    Accumulates mass × survival time; resets to 0 when the species disappears.
    Greater mass and longer survival → higher activity score.
    """
    activity = 0.0
    for alive, mass in zip(record.alive_steps, record.mass_history):
        if alive:
            activity += mass
        else:
            activity = 0.0   # reset on extinction
    return activity

def non_neutral_activity(record: SpeciesRecord, total_mass_history: list[float]) -> float:
    """
    Non-neutral evolutionary activity EA^N (Bedau & Droop 2012, eq. a^N in paper).
    Incremented by (Δ proportion)² only when proportion is increasing.

    Penalizes stasis: a stable equilibrium contributes nothing.
    Rising proportion → positive contribution; falling or flat → 0.
    """
    activity = 0.0
    proportions = [
        (m / total) if total > 0 else 0.0
        for m, total in zip(record.mass_history, total_mass_history)
    ]
    for i in range(1, len(proportions)):
        if not record.alive_steps[i]:
            activity = 0.0
            continue
        delta = proportions[i] - proportions[i - 1]
        if delta > 0:
            activity += delta ** 2   # paper: squared change rewards rapid expansion
    return activity

# ── Diversity metric (§Intrinsic evolution experiments) ───────────────────────

def param_diversity(population: list[list[float]]) -> float:
    """
    D(t) = (1/|P^t|) · Σ_{p,p'∈P^t} ||p - p'||_2
    Average pairwise L2 distance between all active parameter vectors.
    High D → many distinct species coexisting; low D → population converged.
    """
    n = len(population)
    if n < 2:
        return 0.0
    total = 0.0
    for i in range(n):
        for j in range(n):
            diff = sum((a - b) ** 2 for a, b in zip(population[i], population[j]))
            total += math.sqrt(diff)
    return total / n

# ── Multi-species simulation setup (§Simulation settings) ─────────────────────

@dataclass
class MutationBeam:
    """
    Square patch mutation mechanism: applies Gaussian noise to parameter map P
    over a 10×10 region. Larger than single-cell to give mutations room to develop.
    p_mut controls beam appearance probability per time step.
    """
    center:    tuple[int, int]
    patch_size: int = 10          # paper uses 10×10
    noise_std:  float = 1.0       # σ of perturbation (mean=0)

@dataclass
class VanillaSimulation:
    """
    Baseline multi-species experiment (§Model variations / Vanilla).
    64 creatures initialized; only mass conversion between species creates selection.
    High-fitness species = those that preserve and increase total associated mass.
    """
    num_initial_creatures: int = 64
    creature_patch_size:   int = 20    # 20×20 initialization patch per creature
    p_mut:                 float = 0.01

@dataclass
class DissipativeSimulation:
    """
    Dissipative variant (§Dissipative): regularly remove + inject creatures.
    Two new beam types: removal beam and injection beam (adds random creature
    in 100×100 input zone corner of grid).
    Hypothesis: constant novelty influx → higher evolutionary activity.
    """
    base: VanillaSimulation = field(default_factory=VanillaSimulation)
    p_diss: float = 0.01           # rate of dissipative beam appearances

@dataclass
class FoodSimulation:
    """
    Food variant (§Food model, §food_model).
    Creatures decay at fixed rate r_decay; survive by consuming food map Ψ or
    converting matter from other creatures (predation).
    Food map Ψ : L → R_{≥0}; 32 initial food patches of 5×5; new patch added
    with probability p_food per step.
    Introduces minimal criterion (Soros & Stanley 2014): must eat to persist.
    """
    base:        VanillaSimulation = field(default_factory=VanillaSimulation)
    r_decay:     float = 0.001
    r_digest:    float = 0.1
    p_food:      float = 0.01
    food_patches: int  = 32

# ── Evolutionary tree reconstruction (§Results / Evo section) ─────────────────

class ParameterLineage(NamedTuple):
    """
    Parent-child relationship in parameter space, inferred from stochastic
    parameter selection events during reintegration tracking.
    Two species are related if one converted mass from the other and adopted
    a mixed parameter set via the softmax mixing rule.
    """
    parent_id: int
    child_id:  int
    branch_step: int   # simulation step at which the new species first appeared

# ── Lyfe / dissipation pillar (§Introduction) ─────────────────────────────────

class LyfePillar(NamedTuple):
    """
    Bartlett & Wong (2020) proposed 4 pillars of 'lyfe' (generalized life).
    Paper motivates dissipative variant by citing dissipation as one pillar.
    """
    name: str
    description: str

LYFE_PILLARS: list[LyfePillar] = [
    LyfePillar("dissipation",    "continuous energy throughput; far-from-equilibrium"),
    LyfePillar("autocatalysis",  "self-replicating reaction networks"),
    LyfePillar("homeostasis",    "active maintenance of internal state"),
    LyfePillar("learning",       "state changes that improve future performance"),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_count_based_activity_resets() -> None:
    # activity resets to 0 on extinction and accumulates again on re-appearance
    record = SpeciesRecord(
        species=Species(param_id=0, params=[0.5, 0.3], birth_step=0),
        mass_history=[1.0, 2.0, 0.0, 0.5, 1.5],
        alive_steps= [True, True, False, True, True],
    )
    # After gap at step 2, activity resets; steps 3,4 accumulate 0.5+1.5=2.0
    activity = count_based_activity(record)
    assert activity == 2.0

def test_example_non_neutral_ignores_stasis() -> None:
    # flat proportion contributes 0 to non-neutral activity
    record = SpeciesRecord(
        species=Species(param_id=1, params=[0.1], birth_step=0),
        mass_history=[10.0, 10.0, 10.0],
        alive_steps= [True, True, True],
    )
    total_mass = [100.0, 100.0, 100.0]
    assert non_neutral_activity(record, total_mass) == 0.0

def test_example_diversity_single_species() -> None:
    # single species → no pairwise distance → diversity = 0
    pop = [[0.5, 0.3, 0.2]]
    assert param_diversity(pop) == 0.0

def test_example_diversity_two_species() -> None:
    # two species differ in param space; diversity > 0
    pop = [[0.0, 0.0], [1.0, 0.0]]
    d = param_diversity(pop)
    assert d > 0.0

def test_example_lyfe_pillars() -> None:
    assert len(LYFE_PILLARS) == 4
    names = [p.name for p in LYFE_PILLARS]
    assert "dissipation" in names

def test_example_mutation_beam() -> None:
    beam = MutationBeam(center=(50, 50))
    assert beam.patch_size == 10
    area = beam.patch_size ** 2
    assert area == 100

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Flow-Lenia core dynamics (kernels, growth, flow, RT) — covered in 2022 paper concepts
# uncovered: OpenES / evosax optimization loop — standard optimizer, not paper's contribution
# uncovered: phylogenetic tree visualization — rendering concern, not algorithmic idea
# uncovered: large-scale simulation timing / GPU profiling — implementation detail
# uncovered: full EA^N formula with Iverson brackets — trivial extension of count_based_activity
