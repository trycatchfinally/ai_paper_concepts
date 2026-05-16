"""
Christen and Del Fabbro (2020) — "Cybernetical Concepts for Cellular Automaton and
Artificial Neural Network Modelling and Implementation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Generic, Sequence, TypeVar

S = TypeVar("S")           # generic state type — paper uses C++ template meta-programming (§IV.A)
W = TypeVar("W")           # generic weight type (Boolean for CA, float for ANN)


# ── Simondon's philosophical concepts (§II) ───────────────────────────────────

class Regime(Enum):
    VIRTUAL    = auto()  # paper: abstract, unparameterised description of structure + operation
    METASTABLE = auto()  # paper: virtual + initial conditions + update function; "transition regime"
    ACTUAL     = auto()  # paper: executing, concrete computation


# ── Structure: spatial dimension (§II.A, §III.A) ──────────────────────────────

@dataclass
class Entity(Generic[S]):
    """
    paper: 'entity' — local element; cell in CA, neuron in ANN.
    Corresponds to C++ class Entity with template member 'state'.
    """
    state: S   # paper: member data 'state'; type is generic (Boolean, float, etc.)


@dataclass
class Structure(Generic[S, W]):
    """
    paper: structure = entities tuple e + milieu matrix M (§III.A).
    Spatial dimension; no processes or dynamics.
    M is equivalent to an adjacency matrix (§III.A, citing Cormen et al.).
    """
    entities: list[Entity[S]]         # paper: 'systemEntities' vector template; dynamic size
    milieus:  list[list[W]]           # paper: 'milieus' 2D vector; square matrix, size = len(entities)
    # milieu of entity e_i = tuple m_i of q neighbouring entities (§III.A)


# ── Operation: temporal dimension (§II.B, §III.B) ─────────────────────────────

# paper: update function φ: s^{q+1} → s  (eq. 1)
# q+1 inputs: the entity itself + q milieu neighbours
UpdateFunction = Callable[[list[S], list[list[W]]], list[S]]
# Takes (systemEntities, milieus) and returns new entity states


# ── Metastable system (§II.C, §III.C) ─────────────────────────────────────────

@dataclass
class MetastableSystem(Generic[S, W]):
    """
    paper: 'metastable system' — virtual model building blocks fed with actual parameters.
    Combines structure + operation + initial conditions + specific update function.
    Sits between virtual (abstract) and actual (running) regimes.
    """
    structure:       Structure[S, W]
    update_function: UpdateFunction[S, W]
    # actual parameters also include: boundary conditions, number of entities, initial states
    regime: Regime = Regime.METASTABLE


def step(system: MetastableSystem[S, W]) -> list[Entity[S]]:
    """Execute one time step: e^{(t)} → e^{(t+1)} via φ (§III.B, §IV.B)."""
    new_states = system.update_function(
        [e.state for e in system.structure.entities],
        system.structure.milieus,
    )
    return [Entity(s) for s in new_states]


# ── Cellular automaton (§V.A) ──────────────────────────────────────────────────

# paper: 1D two-state CA with periodic boundary conditions (§V.A)
# φ(c_{i-1}^t, c_i^t, c_{i+1}^t) → c_i^{t+1}   (eq. 2)
# 2^3 = 8 possible rules for two-state, radius-1 neighbourhood

CAState = bool   # paper: Σ = {0, 1}; implemented as Boolean

def make_ca_update(rules: dict[tuple[bool, bool, bool], bool]) -> UpdateFunction[bool, bool]:
    """
    paper: 'updateFunction' static method of class CA (§IV.A).
    'rules' encodes the lookup table; Wolfram rule 110 used in experiment (eq. 3–9).
    """
    def update(states: list[bool], milieus: list[list[bool]]) -> list[bool]:
        n = len(states)
        new_states: list[bool] = []
        for i in range(n):
            left   = states[(i - 1) % n]   # periodic boundary condition
            center = states[i]
            right  = states[(i + 1) % n]
            new_states.append(rules[(left, center, right)])
        return new_states
    return update


# Wolfram rule 110 lookup table (§V.A, eq. 3–9)
RULE_110: dict[tuple[bool, bool, bool], bool] = {
    (False, False, False): False,
    (False, False, True):  True,
    (False, True,  False): True,
    (False, True,  True):  True,
    (True,  False, False): False,
    (True,  False, True):  True,
    (True,  True,  False): True,
    (True,  True,  True):  False,
}
# paper: rule 110 is computationally universal (§V.A, citing Wolfram 2002)


# ── Artificial neural network (§V.B) ──────────────────────────────────────────

import math

def ann_input_function(weights: list[float], activations: list[float]) -> float:
    """
    paper: in_j = Σ ω_{i,j} · a_i  (eq. 4).
    Weighted sum of incoming activation signals.
    """
    return sum(w * a for w, a in zip(weights, activations))


def ann_activation_function(in_j: float, threshold: float = 0.5) -> bool:
    """
    paper: threshold activation function g (eq. 5).
    g(in_j) = 0 if in_j < 0.5 else 1.
    """
    return in_j >= threshold


def perceptron_weight_update(
    weight: float,
    learning_rate: float,
    desired: float,
    current_output: float,
    input_activation: float,
) -> float:
    """
    paper: perceptron learning rule (eq. 6).
    ω_{i,j} ← ω_{i,j} + r(y − a_j) · a_i
    """
    return weight + learning_rate * (desired - current_output) * input_activation


# ── Allagmatic method (§I, §II, §VI) ──────────────────────────────────────────

@dataclass
class AllagmaticMethod:
    """
    paper: 'allagmatic' from Greek allatein (change, transformation) — Simondon's term.
    The method operates between abstract (virtual) and concrete (actual) levels,
    producing new models by instantiating entity/milieu/update-function building blocks.
    """
    building_blocks: list[str] = field(default_factory=lambda: [
        "entity",         # local element with generic state
        "milieu",         # neighbourhood/adjacency matrix
        "update_function",  # φ: computes next state from entity + milieu states
    ])
    # Key claim: same three building blocks generate both CAs and ANNs (§VI)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_rule_110_size() -> None:
    # 2^3 = 8 entries in lookup table for two-state radius-1 CA (§V.A)
    assert len(RULE_110) == 8


def test_example_rule_110_universality() -> None:
    # Rule 110 is computationally universal; paper uses it as experiment target
    assert RULE_110[(False, True, False)] is True   # φ(0,1,0) = 1


def test_example_perceptron_update_direction() -> None:
    # Weight moves toward desired output (eq. 6)
    w0   = 0.5
    w_new = perceptron_weight_update(w0, learning_rate=0.1, desired=1.0,
                                     current_output=0.0, input_activation=1.0)
    assert w_new > w0   # weight increased because desired > current


def test_example_threshold_activation() -> None:
    # g(in_j) = 1 when in_j ≥ 0.5 (eq. 5)
    assert ann_activation_function(0.5)  is True
    assert ann_activation_function(0.49) is False


def test_example_three_building_blocks() -> None:
    # The allagmatic metamodel has exactly three building blocks (§III.B)
    m = AllagmaticMethod()
    assert len(m.building_blocks) == 3


def test_example_regimes() -> None:
    # Virtual → Metastable → Actual (§II.C, §III.C)
    regimes = list(Regime)
    assert Regime.VIRTUAL in regimes
    assert Regime.METASTABLE in regimes
    assert Regime.ACTUAL in regimes


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: C++ template meta-programming implementation — language-specific, not the conceptual contribution
# uncovered: random-rule search experiment (§V.A) — iterative search finds rule 110; loop logic not the idea
# uncovered: multilayer ANN experiment convergence statistics — empirical result (< 100k iterations), not an algorithm
# uncovered: Simondon's full metaphysics of individuation — philosophical background, not modelable in code
# uncovered: Peirce's iconic/indexical/symbolic sign types — cited speculatively in conclusion (§VI)
