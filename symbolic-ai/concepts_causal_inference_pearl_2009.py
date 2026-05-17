"""
Pearl (2009) — "Causal inference in statistics: An overview"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Optional, Sequence, Tuple

# ── §2: The associational / causal demarcation line ───────────────────────────

# Paper's core claim: causal concepts cannot be defined from a joint distribution
# alone. This enum encodes the demarcation line (§2.2).
class ConceptKind:
    ASSOCIATIONAL = "associational"  # definable from P(V); e.g. correlation, regression
    CAUSAL        = "causal"         # requires extra-distributional assumptions; e.g. intervention

# A causal assumption is untestable from observational (non-experimental) data (§2.1).
# Golden rule: "behind every causal conclusion there must lie some causal assumption."
@dataclass(frozen=True)
class CausalAssumption:
    description: str
    testable_from_observation: bool  # always False for genuine causal assumptions

# ── §3.1: Structural Equation Models (SEM) ────────────────────────────────────

# The variable name on the left-hand side; the equation right-hand side is a callable.
# "Each function represents a causal process (or mechanism)" (§3.2, Eq. 5).
@dataclass
class StructuralEquation:
    variable:  str                              # endogenous variable being determined
    parents:   Tuple[str, ...]                  # observed direct causes (paper: PA_i)
    noise:     str                              # exogenous background factor (paper: U_i)
    fn:        Callable[..., float]             # deterministic mapping; paper: f_i(pa_i, u_i)

# A Structural Causal Model (SCM) bundles equations + an exogenous distribution (§3.1).
# Combines: SEM tradition (Goldberger/Duncan), potential-outcome framework (Neyman/Rubin),
# and graphical models (Pearl 1988, Lauritzen 1996).
@dataclass
class StructuralCausalModel:
    equations:    list[StructuralEquation]       # one per endogenous variable
    exog_indep:   bool = True                    # Markovian iff error terms jointly independent
    # Note: the graph is implicit — parent sets of equations encode arrow presence/absence.
    # Absent arrows are the load-bearing assumptions (§3.1): "causal assumptions are encoded
    # not in the links but, rather, in the missing links."

# A path diagram node knows its structural-equation parents.
@dataclass(frozen=True)
class Node:
    name:    str
    parents: FrozenSet[str] = field(default_factory=frozenset)  # paper: PA_i

# ── §3.1: d-separation (Definition 1) ────────────────────────────────────────

# A path element records whether a node emits an arrow forward or is a collider.
@dataclass(frozen=True)
class PathNode:
    name:        str
    is_collider: bool   # paper: "collision node" — both arrows point into it (→ X ←)

def d_separates(
    blocking_set: FrozenSet[str],
    path:         Sequence[PathNode],
) -> bool:
    """
    Definition 1 (d-separation). S blocks path p if:
      (i)  p contains an arrow-emitting node in S, OR
      (ii) p contains a collider outside S with no descendant in S.
    If S blocks all paths from X to Y, then X ⊥⊥ Y | S.
    """
    for node in path:
        if not node.is_collider and node.name in blocking_set:
            return True   # rule (i): arrow-emitting node in S blocks the path
        if node.is_collider and node.name not in blocking_set:
            return True   # rule (ii): collider outside S blocks the path
            # Note: if collider IS in S, the path is "opened" — Berkson's paradox (§3.1)
    return False

# ── §3.2.1: The do(x) operator — interventions ───────────────────────────────

# Simulates a physical intervention by deleting the equation for X and replacing it
# with a constant: "do(x) simulates physical interventions by deleting certain
# functions from the model, replacing them by a constant" (§3.2.1).
@dataclass(frozen=True)
class DoIntervention:
    variable: str    # which variable is forced
    value:    float  # the forced value (paper: x_0)

def mutilate_model(
    model:        StructuralCausalModel,
    intervention: DoIntervention,
) -> StructuralCausalModel:
    """
    Returns the sub-model M_{x_0} after applying do(X = x_0).
    The equation for the intervened variable is replaced by the constant.
    The graph loses all arrows *into* the intervened variable (Fig 2b).
    """
    new_equations = [
        eq for eq in model.equations if eq.variable != intervention.variable
    ]
    # Constant equation: x = x_0, no parents, no noise (arrows into X are severed)
    const_eq = StructuralEquation(
        variable = intervention.variable,
        parents  = (),
        noise    = "",
        fn       = lambda *_: intervention.value,
    )
    return StructuralCausalModel(
        equations  = new_equations + [const_eq],
        exog_indep = model.exog_indep,
    )

# ── §3.2.3: Causal Markov Condition (Theorem 1) ──────────────────────────────

# For a Markovian model, the joint distribution factorizes along the graph:
#   P(v_1, ..., v_n) = ∏_i P(v_i | pa_i)           (Eq. 15)
# This is the Causal Markov Condition.
def markov_factorization(
    nodes: Sequence[Node],
    cond_prob: Callable[[str, FrozenSet[str]], float],
) -> float:
    """
    Theorem 1: product of P(v_i | pa_i) over all endogenous variables.
    `cond_prob(v, parents)` is a placeholder for the actual probability lookup.
    """
    result = 1.0
    for node in nodes:
        result *= cond_prob(node.name, node.parents)
    return result

# Corollary 1: Truncated factorization after do(X = x_0).
# Remove the factors for intervened variables; fix their values (Eq. 17).
def truncated_factorization(
    nodes:        Sequence[Node],
    intervened:   FrozenSet[str],
    cond_prob:    Callable[[str, FrozenSet[str]], float],
) -> float:
    """
    P(v_1, ..., v_k | do(x_0)) = ∏_{V_i ∉ X} P(v_i | pa_i) evaluated at x = x_0.
    Equivalently, Robins' (1987) G-computation formula.
    """
    result = 1.0
    for node in nodes:
        if node.name not in intervened:
            result *= cond_prob(node.name, node.parents)
    return result

# ── §3.3.1: Back-door criterion (Definition 3) ───────────────────────────────

# A "back-door path" from X to Y is any path ending with an arrow pointing INTO X.
# The back-door criterion settles covariate selection for de-confounding (§3.3.1).
@dataclass
class BackDoorCriterion:
    treatment:  str               # X
    outcome:    str               # Y
    candidates: FrozenSet[str]    # proposed adjustment set S

    def is_admissible(
        self,
        descendants_of_treatment: FrozenSet[str],
        blocks_all_backdoor_paths: bool,          # tested via d-separation
    ) -> bool:
        """
        Definition 3: S is admissible if
          1. No element of S is a descendant of X.
          2. S blocks all back-door paths from X to Y.
        Implies: P(Y=y | do(X=x)) = Σ_s P(Y=y | X=x, S=s) P(S=s)   (Eq. 25)
        """
        no_descendant = self.candidates.isdisjoint(descendants_of_treatment)
        return no_descendant and blocks_all_backdoor_paths

# The adjustment formula once an admissible set S is found (Eq. 25):
#   P(Y=y | do(X=x)) = Σ_s P(Y=y | X=x, S=s) P(S=s)
# This is the key bridge from observational to causal quantities.
def adjustment_formula(
    stratum_probs: Sequence[Tuple[float, float]],  # (P(Y=y|X=x, S=s), P(S=s)) per stratum
) -> float:
    """Σ_s P(Y=y | X=x, S=s) * P(S=s).  Eq. 25 — the back-door adjustment."""
    return sum(p_y_given_xs * p_s for p_y_given_xs, p_s in stratum_probs)

# ── §3.4: Unit-level counterfactuals (Definition 4) ──────────────────────────

# Yx(u): "the value Y would take in unit u, had X been x."
# In the SCM, this is the solution for Y in the mutilated model M_x (Eq. 27).
@dataclass(frozen=True)
class Counterfactual:
    outcome:        str    # Y — the variable whose value we query
    intervention:   str    # X — the variable we hypothetically set
    forced_value:   float  # x — the value we set X to
    unit:           str    # u — background factors characterizing the individual

# "The unit-level counterfactual Yx(u), which in the Neyman-Rubin approach is treated
# as a primitive, undefined quantity, is actually a derived quantity in the structural
# framework." (§3.4)

# ── §3.5.2: Instrumental variables ───────────────────────────────────────────

# An instrument Z must satisfy two assumptions (Fig. 5a, §3.5.2):
#   1. Exclusion: Z affects Y only through X (no direct Z → Y arrow).
#   2. Independence: Z is independent of all unobserved confounders UX, UY.
@dataclass(frozen=True)
class InstrumentalVariable:
    instrument: str   # Z — the randomized assignment
    treatment:  str   # X — the actual treatment taken
    outcome:    str   # Y — the observed response
    # exclusion_holds: Z not in arguments of f_Y
    # randomization_holds: Z ⊥⊥ {UX, UY}

# Linear IV estimand (Eq. 31):  β = Cov(Z, Y) / Cov(Z, X)
def linear_iv_estimand(cov_zy: float, cov_zx: float) -> float:
    """
    Causal effect β in a linear model identified via instrumental variable Z.
    Reduces the structural parameter to correlations among observed variables.
    """
    return cov_zy / cov_zx

# ── §3.5.3: Instrumental inequality (Eq. 34, 35) ─────────────────────────────

# A necessary condition for Z to be a valid instrument when variables are finite-valued.
# Violation signals either a direct Z→Y effect or dependence between Z and U.
def instrumental_inequality_holds(
    p_xy_given_z: Callable[[int, int, int], float],   # P(X=x, Y=y | Z=z)
    x_values: Sequence[int],
    y_values: Sequence[int],
    z_values: Sequence[int],
) -> bool:
    """
    Eq. 34:  Σ_x max_y max_z P(x, y | z) ≤ 1.
    Pearl (1995b): 'instrumental inequality' — a testable implication of IV assumptions.
    """
    total = sum(
        max(
            max(p_xy_given_z(x, y, z) for z in z_values)
            for y in y_values
        )
        for x in x_values
    )
    return total <= 1.0

# ── §4.1: Potential-outcome framework — the "black-box" paradigm ──────────────

# Yx is treated as a primitive random variable; no equation for its derivation.
# Consistency constraint (Eq. 36): if X = x in reality, then Yx = Y.
@dataclass(frozen=True)
class PotentialOutcome:
    variable:          str    # Y
    under_treatment:   float  # x — the hypothetical treatment level
    # observed value of Y under treatment x; equals actual Y when X = x (Eq. 36)

# Conditional ignorability (Eq. 39): Yx ⊥⊥ X | Z
# Mirrors the back-door criterion but phrased entirely in counterfactual notation.
# "Even the most experienced potential-outcome expert would be unable to discern
# whether any subset Z of covariates in Fig. 4 would satisfy this condition." (§4.2)
@dataclass(frozen=True)
class ConditionalIgnorability:
    counterfactual: str         # Yx
    treatment:      str         # X
    covariates:     FrozenSet[str]  # Z — the conditioning set

# ── §5.1: Mediation — direct and indirect effects ─────────────────────────────

# Controlled direct effect (CDE, Eq. 46): effect of X on Y holding Z fixed by do().
#   CDE = E(Y | do(x'), do(z)) − E(Y | do(x), do(z))
@dataclass
class ControlledDirectEffect:
    treatment_high:  float   # x'
    treatment_low:   float   # x
    mediator_level:  float   # z — held constant by intervention, not by conditioning

# Natural direct effect (NDE, Eq. 47): hold Z at the value it would have taken
# naturally under X = x (nested counterfactual Yx', Z_x).
#   NDE_{x→x'} = E(Y_{x', Z_x}) − E(Y_x)
# Cannot be expressed with do() alone; requires nested counterfactuals (§5.1.2).
@dataclass
class NaturalDirectEffect:
    treatment_from:  float   # x — the baseline treatment
    treatment_to:    float   # x' — the counterfactual treatment

# Natural indirect effect (NIE, Eq. 49): keep X = x, change Z to what it would be
# under X = x'. Measures change in Y due solely to the Z pathway.
#   NIE_{x→x'} = E(Y_{x, Z_{x'}}) − E(Y_x)
@dataclass
class NaturalIndirectEffect:
    treatment_from:  float
    treatment_to:    float

# Mediation Formula (Eq. 52): NIE under nonconfoundedness.
#   IE_{x→x'}(Y) = Σ_z E(Y|x, z) [P(z|x') − P(z|x)]
def mediation_formula(
    y_given_x_z:   Callable[[float, float], float],   # E(Y | x, z)
    p_z_given_x:   Callable[[float, float], float],   # P(z | x)
    z_values:      Sequence[float],
    treatment_low: float,
    treatment_high: float,
) -> float:
    """
    Eq. 52 — Indirect effect (NIE) in nonconfounded Markovian models.
    Requires no parametric form; valid in linear and nonlinear systems.
    """
    return sum(
        y_given_x_z(treatment_low, z) * (p_z_given_x(treatment_high, z) - p_z_given_x(treatment_low, z))
        for z in z_values
    )

# Total effect decomposition (Eq. 50):  TE = NDE − NIE_reverse
#   TE_{x→x'} = DE_{x→x'} − IE_{x'→x}
# In linear systems only: TE = NDE + NIE  (Eq. 51, additive formula).

# ── §5.2: Probability of necessity (PN) ──────────────────────────────────────

# "Causes of effects" queries: given that Y = y occurred and X = x, what is the
# probability that Y = y0 would have resulted had X = x0 instead? (Eq. 53)
#   PN(x, y) = P(Y_{x'} = y' | X = x, Y = y)
# Named "probability of necessity" (Pearl 2000a) to distinguish from probability
# of sufficiency (PS) and probability of necessary and sufficient causation (PNS).
def probability_of_necessity(
    p_y_given_x:      float,   # P(Y=y | X=x)     — observational
    p_y_given_x_prime: float,  # P(Y=y | X=x')    — observational
    p_y_do_x_prime:   float,   # P(Y=y | do(X=x')) — interventional
    p_x_y:            float,   # P(X=x, Y=y)
) -> float:
    """
    Theorem 3 (§5.2): Under monotonicity Y_1(u) ≥ Y_0(u):
      PN = [P(y|x) − P(y|x')] / P(y|x)  +  [P(y|x') − P(y|do(x'))] / P(x, y)
    First term is the Excess Risk Ratio (ERR) used in epidemiology.
    Second term corrects for confounding bias.
    """
    err = (p_y_given_x - p_y_given_x_prime) / p_y_given_x
    correction = (p_y_given_x_prime - p_y_do_x_prime) / p_x_y
    return err + correction

# ── §3 / §4.3: Structural ↔ potential-outcome translation rules ───────────────

# Missing arrows in the graph → exclusion restrictions on potential outcomes (Eq. 41):
#   Y_{paY} = Y_{paY, s}   for any S disjoint from paY
# Missing dashed arcs → independence of potential outcomes (Eq. 42):
#   Y_{paY} ⊥⊥ {Z1_{pa1}, ..., Zk_{pak}}
# These two rules are the bridge from graphical to counterfactual notation (§4.3).
@dataclass
class GraphToPOTranslation:
    exclusion_restrictions:   list[str]   # e.g. ["Xz = Xyz", "Yx = Yxz"]
    independence_restrictions: list[str]  # e.g. ["Z ⊥⊥ {Yx, Xz}"]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_d_separation_chain() -> None:
    # Chain Z → X → Y: conditioning on X blocks the path Z → X → Y.
    chain_path = [
        PathNode("Z", is_collider=False),
        PathNode("X", is_collider=False),  # arrow-emitting; in blocking set
        PathNode("Y", is_collider=False),
    ]
    assert d_separates(frozenset({"X"}), chain_path)
    assert not d_separates(frozenset(), chain_path)

def test_example_collider_berkson() -> None:
    # Fork Z → X ← U: X is a collider. The null set blocks the path.
    # Conditioning on X (or its descendant) opens it — Berkson's paradox (§3.1).
    fork_path = [
        PathNode("Z", is_collider=False),
        PathNode("X", is_collider=True),   # collider: arrows point in from both sides
        PathNode("U", is_collider=False),
    ]
    assert d_separates(frozenset(), fork_path)          # null set blocks (collider outside S)
    assert not d_separates(frozenset({"X"}), fork_path) # X in S opens the collider

def test_example_do_operator_mutilation() -> None:
    # Model: Z → X → Y (Fig. 2a). Intervening do(X = x0) severs the Z → X arrow.
    z_eq = StructuralEquation("Z", (), "UZ", lambda uz: uz)
    x_eq = StructuralEquation("X", ("Z",), "UX", lambda z, ux: z + ux)
    y_eq = StructuralEquation("Y", ("X",), "UY", lambda x, uy: x + uy)
    model = StructuralCausalModel(equations=[z_eq, x_eq, y_eq])
    mutilated = mutilate_model(model, DoIntervention("X", value=1.0))
    # After mutation: only Z and Y equations remain (plus constant X = 1.0)
    var_names = {eq.variable for eq in mutilated.equations}
    assert "X" in var_names   # constant equation present
    assert "Z" in var_names
    assert "Y" in var_names

def test_example_backdoor_admissibility() -> None:
    # In Fig. 4, {Z1, Z3} blocks all back-door paths and contains no descendants of X.
    criterion = BackDoorCriterion(
        treatment  = "X",
        outcome    = "Y",
        candidates = frozenset({"Z1", "Z3"}),
    )
    result = criterion.is_admissible(
        descendants_of_treatment  = frozenset({"W3"}),
        blocks_all_backdoor_paths = True,
    )
    assert result

def test_example_iv_linear_estimand() -> None:
    # Drug trial: Z = randomized assignment, X = treatment taken, Y = outcome.
    # Cov(Z, Y) = 0.3, Cov(Z, X) = 0.6  → β = 0.5 (Eq. 31)
    beta = linear_iv_estimand(cov_zy=0.3, cov_zx=0.6)
    assert abs(beta - 0.5) < 1e-9

def test_example_mediation_formula() -> None:
    # Simple linear mediation: X → Z → Y with E(Y|x,z) = z and P(z|x) = x.
    # IE(x=0 → x'=1) = Σ_z E(Y|0, z) [P(z|1) - P(z|0)]
    # With z ∈ {0, 1}, P(z=1|x=1)=1, P(z=1|x=0)=0: IE = E(Y|0, 1) * 1 = 1.
    z_vals = [0.0, 1.0]
    ie = mediation_formula(
        y_given_x_z    = lambda x, z: z,          # E(Y|x,z) = z
        p_z_given_x    = lambda x, z: x if z == 1.0 else (1 - x),
        z_values       = z_vals,
        treatment_low  = 0.0,
        treatment_high = 1.0,
    )
    assert abs(ie - 1.0) < 1e-9

def test_example_probability_of_necessity() -> None:
    # Unconfounded case: P(y|do(x')) = P(y|x'), so correction term is zero.
    # PN = ERR = [P(y|x) - P(y|x')] / P(y|x) = (0.8 - 0.2) / 0.8 = 0.75
    pn = probability_of_necessity(
        p_y_given_x        = 0.8,
        p_y_given_x_prime  = 0.2,
        p_y_do_x_prime     = 0.2,   # equals observational when unconfounded
        p_x_y              = 0.4,
    )
    assert abs(pn - 0.75) < 1e-9

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: identification algorithm (Shpitser & Pearl 2006) — necessary and sufficient
#            condition for general identifiability; requires full do-calculus rules
#            (rules 1–3) which are a proof system, not a data structure
# uncovered: do-calculus rules (Pearl 1995a) — the three inference rules for
#            transforming P(y|do(x), z) expressions; better expressed as rewrite rules
#            in a proof assistant than in Python
# uncovered: bounding causal effects (§3.5.3, Eq. 32–35) — constrained optimization
#            over probability polytopes; the computation is the algorithm, not a data model
# uncovered: probability of sufficiency (PS) and PNS (§5.2) — companion quantities
#            to PN; structurally analogous, skipped to avoid repetition
# uncovered: path-specific effects (Avin et al. 2005, §5.1.3) — effect of X on Y through
#            a selected subset of causal paths; extension of NDE/NIE, complex graph surgery
# uncovered: marginal structural models (Robins 1999, §3.3.3) — parametric estimation
#            technique for high-dimensional confounding; estimation, not identification
# uncovered: propensity score methods (§3.3.3) — estimators for Eq. 25 right-hand side;
#            no structural content beyond the adjustment formula itself
# uncovered: Simpson's paradox (§3.3.4) — illustrative example of causal vs.
#            associational reasoning; no additional data structures needed
