"""
Wolfram (1984) — "Universality and Complexity in Cellular Automata"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np

# ── CA Formalism (§2) ──────────────────────────────────────────────────────────

# paper notation: a_i^(t) — value of site i at time t
# k = number of possible states per site (typically 2 for binary/elementary CAs)
# r = range; neighborhood of a site has 2r+1 sites
# Rule function F maps a neighborhood of 2r+1 values to the next center value.

StateArray = np.ndarray   # dtype int, shape (N,)

@dataclass
class OneDimCA:
    """
    One-dimensional cellular automaton with k states and range r.
    paper: "a_i^(t) = F(a_{i-r}^(t-1), ..., a_{i+r}^(t-1))"  (eq. 2.1)
    """
    k: int                              # states per site: values in {0, ..., k-1}
    r: int                              # range; neighborhood size = 2r+1
    rule: Callable[..., int]            # paper: F — the transition function
    size: int = 100                     # number of sites (finite, periodic boundary)

    def step(self, state: StateArray) -> StateArray:
        """Apply rule simultaneously to all sites (synchronous update)."""
        n = len(state)
        new_state = np.zeros(n, dtype=int)
        for i in range(n):
            neighborhood = tuple(state[(i + j) % n] for j in range(-self.r, self.r + 1))
            new_state[i] = self.rule(*neighborhood)
        return new_state

    def evolve(self, initial: StateArray, steps: int) -> list[StateArray]:
        """Return list of configurations from t=0 to t=steps."""
        history = [initial.copy()]
        current = initial.copy()
        for _ in range(steps):
            current = self.step(current)
            history.append(current.copy())
        return history


# ── Rule Number Encoding (§2, eq. 2.6) ────────────────────────────────────────

def rule_number_to_function(rule_num: int, k: int = 2, r: int = 1) -> Callable[..., int]:
    """
    Decode Wolfram's 'rule number' R_v into a transition function.
    paper: "The form of the function F may be specified by a 'rule number'" (§2)
    For elementary CAs (k=2, r=1): 256 possible rules numbered 0–255.
    Each rule number's binary representation gives outputs for all 8 neighborhoods.
    """
    neighborhood_size = 2 * r + 1
    num_neighborhoods = k ** neighborhood_size

    def transition(*neighborhood: int) -> int:
        # Convert neighborhood tuple to index (base-k number)
        index = 0
        for val in neighborhood:
            index = index * k + val
        # Extract bit at position index from rule_num
        return (rule_num >> index) & 1

    return transition


def totalistic_rule(code: int, k: int, r: int) -> Callable[..., int]:
    """
    'Totalistic' rule: next state depends only on the sum of neighborhood values.
    paper: "Such rules give equal weight to all sites in a neighbourhood" (§2, eq. 2.3)
    Totalistic rules are a strict subset of all rules; paper shows they exhibit
    behaviour characteristic of all classes (§3).
    """
    def transition(*neighborhood: int) -> int:
        total = sum(neighborhood)
        return (code >> total) & (k - 1)
    return transition


# ── Four Behaviour Classes (§3) ────────────────────────────────────────────────

class BehaviourClass:
    """
    Wolfram's four universality classes for 1D CA behaviour.
    Determined empirically by observing evolution from disordered initial states.

    paper (§3): "all one-dimensional cellular automata fall into four distinct
    universality classes"

    Analogy to continuous dynamical systems (§3):
        Class 1 ↔ fixed-point attractor (limit point)
        Class 2 ↔ periodic attractor   (limit cycle)
        Class 3 ↔ chaotic attractor    (strange attractor)
        Class 4 ↔ complex / edge-of-chaos (conjectured universal computation)
    """
    CLASS_1 = 1   # evolves to homogeneous fixed state; all info erased
    CLASS_2 = 2   # evolves to simple periodic or stable structures
    CLASS_3 = 3   # chaotic aperiodic behaviour; sensitive to initial conditions
    CLASS_4 = 4   # complex localized structures; long transients; computationally universal


# ── Attractor Structure (§3) ───────────────────────────────────────────────────

@dataclass
class Attractor:
    """
    paper: "trajectories … become concentrated onto 'attractors'" (§1)
    CA evolution is typically irreversible; configuration space trajectories merge.
    """
    period: int          # 1 = fixed point, >1 = limit cycle
    basin_size: int      # number of initial states that lead to this attractor
    behaviour_class: int # which Wolfram class this attractor exemplifies


# ── Information / Entropy Measures (§4) ───────────────────────────────────────

def spatial_entropy(state: StateArray, k: int) -> float:
    """
    Approximate spatial entropy of a configuration.
    paper §4: "entropies and dimensions which characterize global features of
    cellular automaton evolution"
    For class 3, entropy remains near maximum; for class 1, it collapses to 0.
    """
    counts = np.bincount(state, minlength=k)
    probs = counts / len(state)
    entropy = -float(np.sum(probs[probs > 0] * np.log2(probs[probs > 0])))
    return entropy


# ── Predictability and Computation (§5–§8) ────────────────────────────────────

@dataclass
class PredictabilityProfile:
    """
    paper (§1, §8): each class allows different levels of prediction.

    Class 1: outcome independent of initial state (probability 1)
    Class 2: site value at large t determined by a limited initial region
    Class 3: site value depends on ever-increasing region; conjectured to have
             simple algorithm despite chaos
    Class 4: site value may require simulation of the full CA evolution —
             "no effective prediction is possible; behaviour may be determined
             only by explicit simulation" (§1)
    """
    behaviour_class: int

    @property
    def computationally_irreducible(self) -> bool:
        """
        Class 4 CAs are conjectured to exhibit computational irreducibility:
        the only way to determine their long-time behaviour is to run them.
        paper: "properties of its infinite time behaviour are undecidable" (abstract)
        """
        return self.behaviour_class == BehaviourClass.CLASS_4


# ── Cone of Influence / Propagation Speed ─────────────────────────────────────

def influence_radius(r: int, t: int) -> int:
    """
    After t steps, a site can influence at most r*t sites in each direction.
    paper: "a region of at most 1+2rt sites may be affected by a given initial
    site value" after t steps.  (§2)
    """
    return r * t


# ── Additive / Linear Rules (§2) ──────────────────────────────────────────────

def additive_rule_output(neighborhood: Sequence[int], coeffs: Sequence[int], k: int) -> int:
    """
    Additive (linear) CA rule: next state = linear combination of neighbors mod k.
    paper: "additive superposition principle … makes possible algebraic analysis" (§2)
    These rules are analytically tractable via linear algebra over GF(k).
    """
    return int(sum(c * v for c, v in zip(coeffs, neighborhood))) % k


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_rule30_class3() -> None:
    # Rule 30 (k=2, r=1) is the canonical class-3 chaotic CA
    fn = rule_number_to_function(30)
    ca = OneDimCA(k=2, r=1, rule=fn, size=50)
    initial = np.zeros(50, dtype=int)
    initial[25] = 1
    history = ca.evolve(initial, steps=20)
    # entropy should stay high (chaotic), not collapse
    assert spatial_entropy(history[-1], k=2) > 0.5

def test_example_rule110_class4() -> None:
    # Rule 110 is the canonical class-4 CA (later proved Turing-complete)
    fn = rule_number_to_function(110)
    assert fn(0, 0, 0) == 0   # quiescent neighborhood stays quiescent
    assert fn(0, 1, 1) == 1

def test_example_rule0_class1() -> None:
    # Rule 0: all outputs are 0 → everything dies → class 1
    fn = rule_number_to_function(0)
    ca = OneDimCA(k=2, r=1, rule=fn, size=10)
    initial = np.ones(10, dtype=int)
    history = ca.evolve(initial, steps=2)
    assert all(v == 0 for v in history[-1])

def test_example_influence_radius() -> None:
    # after 10 steps with r=1, a perturbation can affect at most 10 neighbors
    assert influence_radius(r=1, t=10) == 10

def test_example_predictability_class4() -> None:
    # class 4 is computationally irreducible
    profile = PredictabilityProfile(behaviour_class=BehaviourClass.CLASS_4)
    assert profile.computationally_irreducible is True

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: rigorous formal proofs of class membership — paper explicitly notes it is not a "rigorous mathematical treatment" (§2)
# uncovered: fractal / dimension measures for class-3 patterns — requires iterated function system machinery beyond paper's scope here
# uncovered: formal rule composition algebra — discussed briefly (§2); adds algebra not computation insight
# uncovered: undecidability argument for class 4 — mathematical existence argument, code adds no insight
