"""
Freeth, Wojcik et al. (2021) — "A Model of the Cosmos in the ancient Greek
Antikythera Mechanism"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from math import gcd

# ── Customary Cosmological Order (CCO) ────────────────────────────────────────
# Both the Front Cover Inscription (FCI) and Back Cover Inscription (BCI)
# list bodies in CCO: Moon, Mercury, Venus, Sun, Mars, Jupiter, Saturn.
# "Adding Moon and Sun gives the customary cosmological order" (paper §Inscriptional Evidence).

CCO: list[str] = ["Moon", "Mercury", "Venus", "Sun", "Mars", "Jupiter", "Saturn"]

# Display adds Date and Nodes → 9 outputs total on the ring system.
RING_OUTPUTS: list[str] = ["Moon", "Nodes", "Mercury", "Venus", "Sun",
                            "Mars", "Jupiter", "Saturn", "Date"]


# ── Period relations ───────────────────────────────────────────────────────────
# A period relation (s, y) encodes "s synodic cycles in y years".
# Key requirement: factorizable with prime factors < 100, so gears stay < 100 teeth.

class PlanetClass(Enum):
    INFERIOR = "inferior"   # Mercury, Venus — inside Earth's orbit
    SUPERIOR = "superior"   # Mars, Jupiter, Saturn — outside Earth's orbit


@dataclass
class PeriodRelation:
    """
    Encodes an (s, y) period relation and checks mechanizability.
    paper: "period relations, such as 5 synodic cycles in 8 years for Venus" §Period relations
    """
    synodic_cycles: int   # s
    years:          int   # y
    source:         str   # e.g. "FCI", "Babylonian_GYT", "UPP"

    def is_factorizable_under(self, max_prime: int = 100) -> bool:
        """True if all prime factors of both s and y are < max_prime."""
        def all_primes_small(n: int) -> bool:
            d = 2
            while d * d <= n:
                if n % d == 0:
                    while n % d == 0:
                        n //= d
                    if d >= max_prime:
                        return False
                d += 1
            return n < max_prime
        return all_primes_small(self.synodic_cycles) and all_primes_small(self.years)


# Period relations discovered in the FCI (paper §Period relations and Fig. 1b).
VENUS_PERIOD   = PeriodRelation(289, 462, "FCI")   # ≈ accurate; from UPP
SATURN_PERIOD  = PeriodRelation(427, 442, "FCI")   # ≈ accurate; from UPP
VENUS_BABYLON  = PeriodRelation(720, 1151, "Babylonian_ACT")   # accurate but not factorizable
VENUS_SIMPLE   = PeriodRelation(5, 8, "Babylonian_GYT")        # known but inaccurate

# Derived via UPP (paper §Discovering cycles).
MERCURY_PERIOD = PeriodRelation(1513, 480, "UPP")   # 17 × 89, shares factor 17 with Venus
MARS_PERIOD    = PeriodRelation(133, 284, "UPP")    # shares factor 7 with Saturn (approx)
JUPITER_PERIOD = PeriodRelation(76, 152, "UPP")     # shares factor 7; one of two options


# ── Unconstrained Parmenides Process (UPP) ─────────────────────────────────────
# "A dialogue of Plato was named after Parmenides of Elea."  §Discovering cycles

@dataclass
class UPPState:
    """
    State of one iteration of the Unconstrained Parmenides Process.

    Classic Parmenides: given p/q < θ < r/s, the mediant (p+r)/(q+s) is a
    better approximation.  UPP removes the constraint that θ is known exactly —
    the designer picks the under/over-estimate branch by factorizability & economy.
    paper: "modify the Parmenides Process, so it is not constrained by knowledge of errors"
    """
    lo_synodic: int   # p  (lower bound synodic count)
    lo_years:   int   # q
    hi_synodic: int   # r  (upper bound synodic count)
    hi_years:   int   # s

    def mediant(self) -> tuple[int, int]:
        """(p+r, q+s) — the Parmenides mediant."""
        return (self.lo_synodic + self.hi_synodic,
                self.lo_years   + self.hi_years)

    def next_lower(self) -> "UPPState":
        """Combine mediant with hi to produce a better underestimate."""
        ms, my = self.mediant()
        return UPPState(ms, my, self.hi_synodic, self.hi_years)

    def next_upper(self) -> "UPPState":
        """Combine lo with mediant to produce a better overestimate."""
        ms, my = self.mediant()
        return UPPState(self.lo_synodic, self.lo_years, ms, my)


def upp_iterations(
    lo: tuple[int, int], hi: tuple[int, int], max_iter: int = 10
) -> list[tuple[int, int]]:
    """
    Generate candidate period relations via UPP.  Returns mediants in order.
    paper Fig. 2c,d: exhaustive linear combinations generated systematically.
    """
    state = UPPState(lo[0], lo[1], hi[0], hi[1])
    results: list[tuple[int, int]] = []
    for _ in range(max_iter):
        m = state.mediant()
        results.append(m)
        state = state.next_lower()   # always take lower branch for illustration
    return results


# ── Three criteria for selecting period relations ─────────────────────────────

def is_accurate(pr: PeriodRelation, reference: PeriodRelation, tol: float = 0.01) -> bool:
    """
    True if pr/reference ratio is close to 1.
    paper: "criteria of accuracy, factorizability and economy" §Discovering cycles
    """
    ratio = (pr.synodic_cycles / pr.years) / (reference.synodic_cycles / reference.years)
    return abs(ratio - 1.0) < tol


def shared_prime_factors(a: int, b: int) -> set[int]:
    """
    Return the set of prime factors common to both integers.
    Shared primes enable gear sharing (economy criterion).
    """
    def prime_factors(n: int) -> set[int]:
        factors: set[int] = set()
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors.add(d)
                n //= d
            d += 1
        if n > 1:
            factors.add(n)
        return factors
    return prime_factors(a) & prime_factors(b)


# ── Epicyclic gear systems ─────────────────────────────────────────────────────
# Each planet mechanism mounts gears on other gears (epicyclic).
# Fixed gear at centre meshes with first epicyclic gear; b1 or CP drives the carrier.

@dataclass
class EpicyclicMechanism:
    """
    Epicyclic gear train for one body.
    paper Fig. 3: "Fixed gears are underlined; blue gears calculate synodic cycles;
    red gears calculate years; black gears are idler gears"
    """
    body:            str
    planet_class:    PlanetClass
    period_relation: PeriodRelation
    fixed_gear_teeth: int    # centre-fixed gear; teeth count encodes part of period relation
    n_gears:         int     # total gears in train

    # Variable motion via pin-and-follower or pin-and-slot (turquoise in Fig. 3).
    has_pin_and_slot: bool = False   # True for complex period relations


# Shared fixed gears (paper Fig. 3e, f and §Theoretical mechanisms).
FIXED_INFERIOR = 51   # shared between Mercury (factor 17×3) and Venus (289 = 17²)
FIXED_SUPERIOR = 56   # shared between Mars, Jupiter, Saturn, and true Sun (7 × 8)

MECHANISMS: list[EpicyclicMechanism] = [
    EpicyclicMechanism("Mercury", PlanetClass.INFERIOR, MERCURY_PERIOD, FIXED_INFERIOR, 5, True),
    EpicyclicMechanism("Venus",   PlanetClass.INFERIOR, VENUS_PERIOD,   FIXED_INFERIOR, 5, True),
    EpicyclicMechanism("Mars",    PlanetClass.SUPERIOR, MARS_PERIOD,    FIXED_SUPERIOR, 7, True),
    EpicyclicMechanism("Jupiter", PlanetClass.SUPERIOR, JUPITER_PERIOD, FIXED_SUPERIOR, 7, True),
    EpicyclicMechanism("Saturn",  PlanetClass.SUPERIOR, SATURN_PERIOD,  FIXED_SUPERIOR, 7, True),
]


# ── Ring display ───────────────────────────────────────────────────────────────
# "a ring system with nine outputs … carried by nested tubes with arms supporting the rings"
# (paper §Discussion and results)

@dataclass
class CosmosDisplay:
    """
    Front-face ring display of the ancient Greek Cosmos.
    Each ring is driven by nested coaxial tubes; arms hold the rings.
    Planets indicated by "little spheres"; Sun by a "little golden sphere" with ray.
    paper: BCI description quoted in §Inscriptional Evidence.
    """
    outputs:     list[str]  = field(default_factory=lambda: list(RING_OUTPUTS))
    n_rings:     int        = 9        # one per output
    coaxial_tubes: bool     = True     # nested; no parallax (problem with pointer designs)
    earth_at_centre: bool   = True     # geocentric model

    def display_order(self) -> list[str]:
        """CCO from centre outward, matching BCI description."""
        return self.outputs


# ── Line of Nodes (Dragon Hand) ───────────────────────────────────────────────

@dataclass
class LineOfNodes:
    """
    Hypothetical Dragon Hand showing the Moon's nodal line.
    "no direct physical evidence for an indication of the Line of Nodes"
    Added as hypothetical element; 4-gear epicyclic on Spoke B of b1.
    paper §Theoretical mechanisms.
    """
    n_gears:   int  = 4
    spoke:     str  = "B"      # on Main Drive Wheel b1
    hypothetical: bool = True   # no physical evidence in surviving fragments


# ── Moon phase mechanism ───────────────────────────────────────────────────────

@dataclass
class MoonPhaseDevice:
    """
    Simple differential: subtracts Sun motion from Moon motion to produce phase.
    Displayed on black-and-white sphere at centre of Cosmos.
    paper §Theoretical mechanisms: "follow the original proposal for the Moon phase device
    as a simple differential"
    """
    sphere_colors: tuple[str, str] = ("black", "white")
    mechanism:     str             = "differential_gear"


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_venus_factorizable() -> None:
    # Venus (289, 462): 289 = 17², 462 = 2×3×7×11 — all primes < 100.
    assert VENUS_PERIOD.is_factorizable_under(100)


def test_example_babylon_not_factorizable() -> None:
    # (720, 1151): 1151 is prime and > 100 → not mechanizable.
    assert not VENUS_BABYLON.is_factorizable_under(100)


def test_example_shared_factors_mercury_venus() -> None:
    # Mercury (1513=17×89) and Venus (289=17²) share factor 17.
    common = shared_prime_factors(MERCURY_PERIOD.synodic_cycles, VENUS_PERIOD.synodic_cycles)
    assert 17 in common


def test_example_shared_factors_superior() -> None:
    # Saturn (427=7×61) synodic cycles share factor 7 with fixed gear 56=7×8.
    common = shared_prime_factors(SATURN_PERIOD.synodic_cycles, FIXED_SUPERIOR)
    assert 7 in common


def test_example_upp_mediant() -> None:
    # Seed: (5,8) and (720,1151); first mediant = (725, 1159) — then process iterates.
    state = UPPState(5, 8, 720, 1151)
    ms, my = state.mediant()
    assert ms == 725
    assert my == 1159


def test_example_cco_length() -> None:
    # CCO has 7 bodies; ring system outputs 9 (adds Nodes and Date).
    assert len(CCO) == 7
    assert len(RING_OUTPUTS) == 9


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: full gear tooth-count tables (Supplementary S9) — engineering tables; no new structure
# uncovered: Reconstruction Principles assessment (Supplementary S1) — methodology text; not code
# uncovered: Apollonios deferent/epicycle geometry — mathematical astronomy; proof, not algorithm
# uncovered: Front/Back Cover Inscription line-by-line analysis (Supplementary S2) — epigraphy
# uncovered: true Sun eccentric model details — equivalent epicycle; covered structurally by EpicyclicMechanism
