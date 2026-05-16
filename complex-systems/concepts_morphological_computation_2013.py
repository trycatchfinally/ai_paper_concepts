"""
Zahedi and Ay (2013) — "Quantifying Morphological Computation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import Callable, Sequence


# ── Sensori-motor loop ─────────────────────────────────────────────────────────

@dataclass
class SensoriMotorState:
    """
    One time step of the sensori-motor loop (§2, Fig. 1).
    W is the 'world' variable — morphology + Umwelt (extrinsic).
    S is sensor output (intrinsic) — *not* the sensor hardware.
    A is actuator input (intrinsic) — *not* the actuator hardware.
    C is the controller state (intrinsic).
    """
    W: int  # paper: W_t — world state; everything extrinsic including body morphology and environment
    S: int  # paper: S_t — sensor signal; output of sensors, available to controller
    A: int  # paper: A_t — action signal; input taken by actuators
    C: int  # paper: C_t — controller state


# Causal dependencies in the sensori-motor Bayesian graph (§2, Fig. 1(b)):
#   W_t  → W_{t+1}   (world dynamics, depends also on A_t)
#   W_t  → S_t       (world produces sensor signal)
#   S_t  → C_t       (sensor signal informs controller)
#   C_t  → A_t       (controller produces action)
#   A_t  → W_{t+1}   (action affects world)


# Generative kernel notation (§2):
#   Greek letters denote causal/generative kernels (actual mechanisms).
#   Lower-case p(...|...) denotes conditional probability (calculable but not necessarily causal).
WorldKernel      = Callable[[int, int], float]   # ω(w_{t+1} | w_t, a_t) — world transition
SensorKernel     = Callable[[int, int], float]   # σ(s_t | w_t)          — sensor mapping
ControllerKernel = Callable[[int, int], float]   # κ(a_t | s_t)          — controller/policy


# ── Umwelt ─────────────────────────────────────────────────────────────────────

@dataclass
class Umwelt:
    """
    The part of the environment that the agent can affect and that
    affects the agent (§2, citing von Uexküll). Distinguished from
    the broader environment.
    """
    agent_can_affect: bool  # agent's actions change Umwelt states
    agent_is_affected: bool  # Umwelt states feed back through sensors


# ── Two concepts of morphological computation ──────────────────────────────────

@dataclass
class MorphCompConcept1:
    """
    Concept 1 (§3.2): How much does the *world* contribute to behaviour?
    High morphological computation ↔ world state W_{t+1} is
    predictable from world state W_t without knowing action A_t.
    Low control required.
    """
    # Formalised as mutual information I(W'; W) − I(W'; W, A)  (§3.3 Definition 1, MCW)
    # paper: MCW — Morphological Computation measured via the World variable
    pass


@dataclass
class MorphCompConcept2:
    """
    Concept 2 (§3.2): How little does the *agent's action* contribute
    to behaviour? High morphological computation ↔ small contribution
    of A to W_{t+1} given S.
    """
    # Formalised via conditional mutual information I(W'; A | W)  (§3.3 Definition 2, MCA)
    # paper: MCA — Morphological Computation measured via the Action variable
    pass


# ── Formal measures ────────────────────────────────────────────────────────────

def mutual_information(
    joint: Sequence[Sequence[float]],
    marginal_x: Sequence[float],
    marginal_y: Sequence[float],
) -> float:
    """
    Discrete mutual information I(X; Y) = Σ p(x,y) log p(x,y)/(p(x)p(y)).
    Placeholder — numerical computation not the paper's contribution.
    """
    return 0.0  # stub


def MCW(world_joint: Sequence[Sequence[float]]) -> float:
    """
    Definition 2 (§3.3): Morphological Computation via World variable.
    MCW = I(W'; W) − I(W'; W, A)
    High value ↔ world transition predictable without action signal.
    """
    return 0.0  # stub


def MCA(world_action_joint: Sequence[Sequence[Sequence[float]]]) -> float:
    """
    Definition 1 (§3.3): Morphological Computation via Action variable.
    MCA = I(W'; W) − I(W'; A | W)   (paper's eq. using conditional MI)
    High value ↔ action contributes little to world change.
    """
    return 0.0  # stub


# ── Intrinsic (observable) adaptations ────────────────────────────────────────

def ASOCA(sensor_action_joint: Sequence[Sequence[float]]) -> float:
    """
    Definition 3 (§3.3): Associative intrinsic measure for Concept 1.
    Uses only observable (S, A) signals — no access to hidden W required.
    ASOCA = I(S'; S) − I(S'; S, A)
    """
    return 0.0  # stub


def ASOCW(sensor_action_joint: Sequence[Sequence[float]]) -> float:
    """
    Definition 6 (§3.3): Associative intrinsic measure for Concept 2.
    ASOCW = I(A'; S) approximates how much sensor state drives action state.
    """
    return 0.0  # stub


def CA(sensor_action_joint: Sequence[Sequence[float]]) -> float:
    """
    Definition 4 (§3.3): Causal intrinsic measure for Concept 1.
    Uses interventional (do-calculus) viewpoint.
    """
    return 0.0  # stub


def CW(sensor_action_joint: Sequence[Sequence[float]]) -> float:
    """
    Definition 7 (§3.3): Conditional-dependence intrinsic measure for Concept 2.
    """
    return 0.0  # stub


# ── Information Bottleneck connection ─────────────────────────────────────────

@dataclass
class InformationBottleneckLink:
    """
    §3.4: The authors show that maximising morphological computation under
    MCW/MCA is related to the Information Bottleneck Method (Tishby et al.).
    Maximising MCA ≡ finding compression S→C that retains relevant info about W'.
    """
    relevant_variable:    str = "W_prime"  # W_{t+1} — future world state
    compressed_variable:  str = "A"        # action signal — compressed representation
    bottleneck_variable:  str = "S"        # sensor signal — the bottleneck


# ── Passive Dynamic Walker example ────────────────────────────────────────────

@dataclass
class PassiveDynamicWalker:
    """
    McGeer's walker (§1): walks without any controller (A ≡ 0).
    Paradigm case of morphological computation — behaviour entirely from W.
    MCW = I(W'; W), MCA = I(W'; W) (controller contributes nothing).
    """
    controller_complexity: int = 0  # no on-board computation


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sensori_motor_variables() -> None:
    # W is extrinsic; S, A, C are intrinsic — key conceptual split (§2)
    s = SensoriMotorState(W=3, S=1, A=0, C=2)
    assert s.W != s.S  # world ≠ sensor signal


def test_example_passive_walker_zero_control() -> None:
    # Passive dynamic walker: controller complexity = 0, yet behaviour emerges
    walker = PassiveDynamicWalker()
    assert walker.controller_complexity == 0


def test_example_umwelt_bidirectional() -> None:
    # Umwelt: agent can affect it AND it affects agent (§2)
    u = Umwelt(agent_can_affect=True, agent_is_affected=True)
    assert u.agent_can_affect and u.agent_is_affected


def test_example_ib_link() -> None:
    # Maximising MCA links to Information Bottleneck (§3.4)
    ib = InformationBottleneckLink()
    assert ib.compressed_variable == "A"
    assert ib.bottleneck_variable  == "S"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: numerical validation experiments (§4) — two robotic systems; results are tables/figures, not algorithms
# uncovered: conditional-dependence measure CdA (Definition 5) — variant of CA, omitted for brevity
# uncovered: Mathematica notebook calculations — supplementary appendix, not the conceptual contribution
# uncovered: BigDog hydraulic actuator analysis — illustrative example, not a formal definition
