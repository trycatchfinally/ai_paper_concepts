"""
Dörfler, van der Zander, Bläser & Liśkiewicz (2024) — "From Probability to Counterfactuals:
the Increasing Complexity of Satisfiability in Pearl's Causal Hierarchy"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Pearl's Causal Hierarchy (PCH) ───────────────────────────────────────────
# §1 Introduction: three layers, each strictly more expressive than the previous.
# L1 — Observational/probabilistic: P(x, y) — queries about distributions.
#       "How likely does a patient have both diabetes and high blood pressure?"
# L2 — Interventional: P([x]y) — using the do-operator (Pearl 2009).
#       "How likely is a headache cured if the patient TAKES aspirin?"
#       General: P([x]y) ≠ P(y|x) — intervention differs from conditioning.
# L3 — Counterfactual: P([X=x]Y=y | (X=x', Y=y')) — given observed fact, what
#       would have happened under a different intervention?
#       "Would the patient have survived IF vaccinated, GIVEN that they died unvaccinated?"
# Key structural result: the three layers form a PROPER inclusion hierarchy —
# L1 ⊊ L2 ⊊ L3 in expressive power (§3, Eq. 3).

class PCHLayer(str, Enum):
    L1_OBSERVATIONAL   = "L1-observational"    # P(x, y) — associations only
    L2_INTERVENTIONAL  = "L2-interventional"   # P([x]y)  — do-operator
    L3_COUNTERFACTUAL  = "L3-counterfactual"   # P([X=x]Y=y | observed) — twin worlds


# ── Structural Causal Model (SCM) ─────────────────────────────────────────────
# §2.1: "An SCM is a tuple M = (F, P, U, X)" (Pearl 2009, Sec. 3.2).
# U = exogenous variables (unobserved noise); distribution P over U is given.
# X = endogenous variables X₁, ..., Xₙ; each determined by a mechanism.
# F = functions Fᵢ such that Xᵢ = Fᵢ(PAᵢ, Uᵢ) where PAᵢ ⊆ X are parents.
# Assumption: recursive (acyclic) model — variables ordered so Xᵢ not affected
# by Xⱼ with j > i.
# The SCM determines a joint distribution over all endogenous variables.

@dataclass
class SCM:
    """
    Structural Causal Model: the 'ground truth' for causal reasoning (§2.1).
    F encodes causal mechanisms (deterministic given exogenous noise).
    P encodes the distribution over unobserved exogenous noise variables.
    All three PCH layers are interpreted relative to an SCM.
    """
    variable_names:    list[str]                        # endogenous variables X
    exogenous_names:   list[str]                        # exogenous variables U
    mechanisms:        dict[str, Callable[..., int]]    # F: name → function(pa, u)
    exogenous_dist:    dict[str, float]                 # P: joint prob over U assignments

    def evaluate(self, u_assignment: dict[str, int]) -> dict[str, int]:
        """
        Compute all endogenous variable values given exogenous values (§2.1).
        Recursive evaluation in topological order.
        """
        vals: dict[str, int] = dict(u_assignment)
        for var in self.variable_names:   # topological order assumed
            if var in self.mechanisms:
                vals[var] = self.mechanisms[var](vals)
        return vals

    def intervene(
        self,
        intervention: dict[str, int],
        u_assignment: dict[str, int],
    ) -> dict[str, int]:
        """
        Apply a do-intervention: override Fᵢ with a constant (§2.1).
        P([Xᵢ=xᵢ]Xⱼ=xⱼ) means: force Xᵢ=xᵢ, then evaluate the modified model.
        This is distinct from conditioning: we surgically remove the mechanism for Xᵢ.
        """
        vals: dict[str, int] = dict(u_assignment)
        vals.update(intervention)   # override with intervention values
        for var in self.variable_names:
            if var not in intervention and var in self.mechanisms:
                vals[var] = self.mechanisms[var](vals)
        return vals


# ── Language Hierarchy: Terms and Operators ───────────────────────────────────
# §2.1: Languages of PCH differ in (1) which layer's basic terms they use
# and (2) which operators can be applied: basic | linear (+) | polynomial (·)
# and optionally the summation operator Σ for marginalization.
# The summation operator allows compact marginalization:
#   Σ_x P(Y=1, X=x) = P(Y=1, X=0) + P(Y=1, X=1)    (for binary X)
# WITHOUT Σ, expressing marginalization over m binary variables requires
# an explicit sum of 2^m terms — exponential.

class TermKind(str, Enum):
    BASIC       = "basic"       # bare probabilities P(δ)
    LINEAR      = "linear"      # basic terms + addition
    POLYNOMIAL  = "polynomial"  # linear terms + multiplication

class OperatorSet(str, Enum):
    NO_MARGINAL  = "no-summation"       # no compact marginalization
    WITH_MARGINAL = "with-summation"    # includes Σ summation operator

@dataclass
class PCHLanguage:
    """
    One of the language variants studied in the paper (§2.1, Table 1).
    Each combination of (layer, term_kind, operator_set) is a distinct language.
    The satisfiability complexity depends on this combination.
    """
    layer:        PCHLayer
    term_kind:    TermKind
    operator_set: OperatorSet


# ── Satisfiability Problems ───────────────────────────────────────────────────
# §2.2: SAT*_Lᵢ — does there EXIST a model M satisfying a formula ϕ in language Lᵢ?
# Validity is the dual: does ϕ hold in ALL models?
# Key insight (§Introduction): satisfiability asks if there EXISTS an SCM
# satisfying the formula — no assumptions about graph structure, confounders, etc.
# This is a stronger result than inference given a fixed SCM.

@dataclass
class SatisfiabilityProblem:
    """
    A PCH satisfiability query (§2.2 — SAT*_Lᵢ).
    formula_desc: natural language description of the formula ϕ.
    language: which language ϕ is expressed in.
    """
    formula_desc: str
    language:     PCHLanguage


# ── Main Complexity Results (Table 1) ────────────────────────────────────────
# §3 and §4 (Main contribution):
# For languages WITH the summation operator Σ (compact marginalization):
#   L1 basic/linear + Σ  →  NP^PP-complete    (§3.1)
#   L2 basic/linear + Σ  →  PSPACE-complete   (§3.2–3.3)
#   L3 basic/linear + Σ  →  NEXP-complete     (§3.4)
# Complexity hierarchy: NP^PP ⊆ PSPACE ⊆ NEXP (assuming strict inclusions, §1 Eq. 1)
# This is the FIRST proof of STRICTLY INCREASING complexity across PCH.
# For languages WITHOUT Σ (basic/linear): all three layers are NP-complete
# (Fagin et al. 1990; Mossé et al. 2022) — no increase.
# For polynomial languages + Σ: all layers are succ-∃R-complete (§4).

class ComplexityClass(str, Enum):
    NP          = "NP"            # propositional satisfiability
    NP_PP       = "NP^PP"         # L1 basic/linear + Σ (§3.1)
    PSPACE      = "PSPACE"        # L2 basic/linear + Σ (§3.2–3.3)
    NEXP        = "NEXP"          # L3 basic/linear + Σ (§3.4)
    EXISTS_R    = "exists-R"      # L1/L2/L3 polynomial, no Σ (Mossé et al. 2022)
    SUCC_EXISTS_R = "succ-exists-R"  # L1/L2/L3 polynomial + Σ (§4, Theorem 10)

SATISFIABILITY_COMPLEXITY: dict[tuple[PCHLayer, TermKind, OperatorSet], ComplexityClass] = {
    # Without Σ: all layers, basic and linear → NP-complete (not modeled separately)
    # With Σ: strictly increasing
    (PCHLayer.L1_OBSERVATIONAL,  TermKind.BASIC,      OperatorSet.WITH_MARGINAL):  ComplexityClass.NP_PP,
    (PCHLayer.L1_OBSERVATIONAL,  TermKind.LINEAR,     OperatorSet.WITH_MARGINAL):  ComplexityClass.NP_PP,
    (PCHLayer.L2_INTERVENTIONAL, TermKind.BASIC,      OperatorSet.WITH_MARGINAL):  ComplexityClass.PSPACE,
    (PCHLayer.L2_INTERVENTIONAL, TermKind.LINEAR,     OperatorSet.WITH_MARGINAL):  ComplexityClass.PSPACE,
    (PCHLayer.L3_COUNTERFACTUAL, TermKind.BASIC,      OperatorSet.WITH_MARGINAL):  ComplexityClass.NEXP,
    (PCHLayer.L3_COUNTERFACTUAL, TermKind.LINEAR,     OperatorSet.WITH_MARGINAL):  ComplexityClass.NEXP,
    # Polynomial + Σ: same class across all layers (surprising result)
    (PCHLayer.L1_OBSERVATIONAL,  TermKind.POLYNOMIAL, OperatorSet.WITH_MARGINAL):  ComplexityClass.SUCC_EXISTS_R,
    (PCHLayer.L2_INTERVENTIONAL, TermKind.POLYNOMIAL, OperatorSet.WITH_MARGINAL):  ComplexityClass.SUCC_EXISTS_R,
    (PCHLayer.L3_COUNTERFACTUAL, TermKind.POLYNOMIAL, OperatorSet.WITH_MARGINAL):  ComplexityClass.SUCC_EXISTS_R,
}

def lookup_complexity(lang: PCHLanguage) -> ComplexityClass | None:
    """
    Look up the known satisfiability complexity for a PCH language (Table 1).
    Returns None for cases not covered by this paper's main results.
    """
    return SATISFIABILITY_COMPLEXITY.get(
        (lang.layer, lang.term_kind, lang.operator_set)
    )


# ── Why Marginalization Increases Complexity ─────────────────────────────────
# §3.1: The summation operator Σ combined with Boolean probability formulas
# allows COUNTING the satisfying assignments of Boolean formulas.
# Specifically: Σ_{y₁}...Σ_{yₙ} P(φ) = (number of satisfying assignments to φ)
# Counting satisfying assignments is the canonical PP-complete problem.
# Therefore SAT at L1 with Σ requires NP (existential search for a model)
# AND PP (counting within the model) → NP^PP-complete (§3.1, Lemma 3).
# At L2 and L3, the do-operator and counterfactual twin worlds add additional
# exponential structure beyond counting → PSPACE and NEXP respectively.

@dataclass
class MarginalCountingArg:
    """
    Illustrates WHY Σ raises complexity at L1 (§3.1 proof sketch).
    The key: Σ_x P(φ(x)) counts satisfying assignments to propositional formula φ.
    Counting is PP-hard, and finding an SCM satisfying the count is NP-hard,
    yielding NP^PP-hardness.
    """
    formula_name:         str   # name of the Boolean formula φ
    num_variables:        int   # n: number of variables summed over
    # Σ_x P(φ(x)) computes a quantity in [0, 2^n] counting satisfying assignments


# ── Counterfactual Twin World Semantics ───────────────────────────────────────
# §2.1 and §3.4: Counterfactual queries require the "twin world" construction.
# To evaluate P([X=x]Y=y | (X=x', Y=y')):
#   1. Fix exogenous values U that are consistent with the OBSERVED fact (X=x', Y=y').
#   2. In a HYPOTHETICAL copy of the SCM, apply the intervention [X=x].
#   3. Evaluate P(Y=y) in that hypothetical copy given the consistent U.
# The NEXP-completeness of L3+Σ arises because verifying/finding a model
# requires reasoning about all these consistent U assignments simultaneously.

@dataclass
class CounterfactualQuery:
    """
    A counterfactual probability query P([X=x]Y=y | (X=x', Y=y')) (§2.1).
    observed_var:   X
    observed_val:   x' (what was actually observed for X)
    observed_outcome: y' (what actually happened to Y)
    interv_var:     X (same variable; intervention overrides it)
    interv_val:     x (the hypothetical value)
    query_outcome:  y (the counterfactual outcome to evaluate probability of)
    """
    observed_var:     str
    observed_val:     int
    observed_outcome: int     # y' — what actually happened
    interv_var:       str     # same as observed_var in standard usage
    interv_val:       int     # x — the hypothetical intervention
    query_outcome:    int     # y — the outcome we ask about


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_complexity_lookup_increasing() -> None:
    # §3: complexity strictly increases with PCH layer when Σ is present
    l1 = PCHLanguage(PCHLayer.L1_OBSERVATIONAL,  TermKind.LINEAR, OperatorSet.WITH_MARGINAL)
    l2 = PCHLanguage(PCHLayer.L2_INTERVENTIONAL, TermKind.LINEAR, OperatorSet.WITH_MARGINAL)
    l3 = PCHLanguage(PCHLayer.L3_COUNTERFACTUAL, TermKind.LINEAR, OperatorSet.WITH_MARGINAL)
    assert lookup_complexity(l1) == ComplexityClass.NP_PP
    assert lookup_complexity(l2) == ComplexityClass.PSPACE
    assert lookup_complexity(l3) == ComplexityClass.NEXP


def test_example_polynomial_same_across_layers() -> None:
    # §4, Theorem 10: polynomial + Σ is succ-∃R-complete at ALL layers
    # (surprising: counterfactual not harder than probabilistic in this language)
    for layer in (PCHLayer.L1_OBSERVATIONAL, PCHLayer.L2_INTERVENTIONAL, PCHLayer.L3_COUNTERFACTUAL):
        lang = PCHLanguage(layer, TermKind.POLYNOMIAL, OperatorSet.WITH_MARGINAL)
        assert lookup_complexity(lang) == ComplexityClass.SUCC_EXISTS_R


def test_example_scm_evaluate_and_intervene() -> None:
    # §2.1: SCM evaluate vs intervene differ — do(X=x) ≠ conditioning on X=x
    # Minimal 2-variable SCM: X₁ = U₁, X₂ = X₁ (copy mechanism)
    scm = SCM(
        variable_names=["X1", "X2"],
        exogenous_names=["U1"],
        mechanisms={
            "X1": lambda v: v["U1"],
            "X2": lambda v: v["X1"],
        },
        exogenous_dist={"U1=0": 0.5, "U1=1": 0.5},
    )
    # Natural evaluation: X1=U1, X2=X1=U1
    natural = scm.evaluate({"U1": 1})
    assert natural["X1"] == 1 and natural["X2"] == 1

    # Intervention do(X1=0): override X1=0 regardless of U1; X2=X1=0
    intervened = scm.intervene({"X1": 0}, {"U1": 1})
    assert intervened["X1"] == 0 and intervened["X2"] == 0


def test_example_counterfactual_query_structure() -> None:
    # §2.1: counterfactual "would patient have survived if vaccinated, given they died unvaccinated?"
    q = CounterfactualQuery(
        observed_var="vaccinated",    observed_val=0,   # X=x': not vaccinated
        observed_outcome=0,                              # Y=y': died
        interv_var="vaccinated",      interv_val=1,     # [X=x]: intervene vaccinate
        query_outcome=1,                                 # Y=y: survived?
    )
    # The query is well-formed: asks P([vaccinated=1]survived=1 | (vaccinated=0, survived=0))
    assert q.interv_val != q.observed_val   # intervention differs from observation


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Lemma 3 NP^PP-hardness proof (§3.1) — E-MajSat reduction encoding
#            counting as a probabilistic sum; mathematical proof, not a concept
# uncovered: PSPACE-completeness of L2 (§3.2–3.3) — requires encoding TQBF
#            (true quantified Boolean formula) via interventional marginalization;
#            the structural insight is captured by SATISFIABILITY_COMPLEXITY
# uncovered: NEXP-completeness of L3 (§3.4) — requires exponentially-spaced
#            twin worlds; mathematical hardness argument, not a code concept
# uncovered: succ-∃R definition details (§2.2) — Boolean circuit encoding of
#            ETR as succinct circuit; the class is captured by ComplexityClass enum
# uncovered: backdoor adjustment example (§1) —
#            P([x]y) = Σ_z P(y|x,z)P(z); canonical L2 formula illustration
