"""
Pearl (2012) — "The Do-Calculus Revisited"
UAI-2012 Keynote, Catalina, CA.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Mapping, NamedTuple, Optional, Sequence, Set


# ── Structural Equation Model (§1.1) ──────────────────────────────────────────

@dataclass
class SEM:
    """Structural equation model M = (U, V, F, P_U).  Definition 1, §1.1."""

    exogenous:   FrozenSet[str]                         # U — background variables, never caused by V
    endogenous:  FrozenSet[str]                         # V = {V1, ..., Vn}
    functions:   Mapping[str, Callable[..., object]]    # F — fi: (pai, u) → vi  (paper: "structural equations")
    parents:     Mapping[str, FrozenSet[str]]           # PAi ⊆ U ∪ V \ {Vi}  for each Vi


@dataclass
class CausalDAG:
    """Causal diagram G derived from a SEM.  §1.1.

    Arrows are drawn from each PAi member toward Vi.  Two derived graphs are
    used throughout the paper:
      G_overline_X  — delete incoming arrows to X  (paper notation: G with overline X)
      G_underline_X — delete outgoing arrows from X (paper notation: G with underline X)
    """

    nodes:  FrozenSet[str]
    edges:  FrozenSet[tuple[str, str]]          # (parent, child) directed edges

    def delete_incoming(self, nodes: FrozenSet[str]) -> CausalDAG:
        """Return G_X̄ — delete all arrows *into* X.  Used for Rules 1 and 2."""
        surviving = frozenset(
            (p, c) for (p, c) in self.edges if c not in nodes
        )
        return CausalDAG(self.nodes, surviving)

    def delete_outgoing(self, nodes: FrozenSet[str]) -> CausalDAG:
        """Return G_X — delete all arrows *from* X.  Used for Rules 2 and 3."""
        surviving = frozenset(
            (p, c) for (p, c) in self.edges if p not in nodes
        )
        return CausalDAG(self.nodes, surviving)

    def delete_incoming_and_outgoing(
        self, x_nodes: FrozenSet[str], z_nodes: FrozenSet[str]
    ) -> CausalDAG:
        """Return G_X̄Z — delete incoming to X and outgoing from Z.  Used in Rule 3."""
        no_in  = self.delete_incoming(x_nodes)
        no_out = no_in.delete_outgoing(z_nodes)
        return no_out

    def ancestors_of(self, nodes: FrozenSet[str]) -> FrozenSet[str]:
        """Helper: transitive parents.  Needed for the Z(W) ancestor filter in Rule 3."""
        found: Set[str] = set(nodes)
        frontier: Set[str] = set(nodes)
        while frontier:
            parents = {p for (p, c) in self.edges if c in frontier} - found
            found |= parents
            frontier = parents
        return frozenset(found)

    def d_separated(
        self, y: FrozenSet[str], z: FrozenSet[str], conditioning: FrozenSet[str]
    ) -> bool:
        """Stub: return True iff Y ⊥⊥ Z | conditioning in this graph.

        Full d-separation requires the Bayes Ball / reachability algorithm;
        the body is intentionally left as a stub because the algorithm is not
        the paper's contribution — the do-calculus rules that invoke it are.
        """
        raise NotImplementedError  # pragma: no cover


# ── The do-operator and post-intervention distribution (§1.1) ─────────────────

@dataclass
class Intervention:
    """do(X = x) — simulates physically forcing X to value x.

    Formally, do(x) mutilates M: delete all fi for Xi ∈ X, replace with Xi = xi.
    The resulting model is denoted Mx.  §1.1, eq. (1).
    """

    variable: str    # X
    value:    object # x

def postintervention_distribution(
    model: SEM, intervention: Intervention
) -> Callable[[str, object], float]:
    """P_M(y | do(x)) = P_{Mx}(y).  §1.1, eq. (1).

    Returns a probability function over outcome Y under the mutilated model Mx.
    The actual computation is model-specific; this is a typed interface.
    """
    raise NotImplementedError  # pragma: no cover


# ── Identifiability (§1.1, Definition 2) ─────────────────────────────────────

class Identifiability(NamedTuple):
    """A causal query Q(M) is identifiable given assumptions A if:
    P(M1) = P(M2) and A ⊢ both ⟹ Q(M1) = Q(M2).
    Definition 2, §1.1, eq. (2).

    Consequence: if identifiable, Q depends only on the observational distribution P,
    not on the hidden functional details of M.
    """

    query:        str   # symbolic do-expression, e.g. "P(y|do(x),z)"
    assumptions:  str   # the causal diagram G (or other structural constraints)
    is_identifiable: bool


# ── Three Rules of do-calculus (§1.2) ─────────────────────────────────────────

# Each rule fires when a conditional independence holds in a specific mutilated graph.
# Repeated application aims to eliminate all do-operators, yielding a do-free
# (observational) expression estimable from non-experimental data.  §1.2.

# Rule 1 — Insertion/deletion of observations.  Eq. (3).
#   P(y | do(x), z, w) = P(y | do(x), w)
#   condition: Y ⊥⊥ Z | X, W  in  G_{X̄}
#
# Rule 2 — Action/observation exchange.  Eq. (4).
#   P(y | do(x), do(z), w) = P(y | do(x), z, w)
#   condition: Y ⊥⊥ Z | X, W  in  G_{X̄Z}  (overline X, underline Z)
#
# Rule 3 — Insertion/deletion of actions.  Eq. (5).
#   P(y | do(x), do(z), w) = P(y | do(x), w)
#   condition: Y ⊥⊥ Z | X, W  in  G_{X̄, Z(W)}
#              where Z(W) = Z-nodes that are NOT ancestors of any W-node in G_X

DoRule = int   # 1, 2, or 3 — identifies which rule to attempt

@dataclass
class DoCalculusStep:
    """One application of a do-calculus rule during an identification derivation."""

    rule:          DoRule
    before:        str          # expression before the rule fires
    after:         str          # expression after the rule fires
    graph_used:    str          # which mutilated graph was checked for d-separation
    independence:  str          # the d-separation statement that licensed the step

def identification_derivation(
    query: str, dag: CausalDAG
) -> Optional[list[DoCalculusStep]]:
    """Attempt to eliminate all do-operators from query using the three rules.

    Returns a sequence of rule applications, or None if Q is not identifiable.
    Completeness (Shpitser & Pearl 2006; Huang & Valtorta 2006): if no derivation
    exists, Q is provably non-identifiable.  §1.2.
    """
    ...  # pragma: no cover


# ── Mediation analysis: CDE and NDE (§2) ──────────────────────────────────────

@dataclass
class MediationModel:
    """X → M → Y model with optional covariate set W.  Fig. 1, §2.

    M here is the mediating variable (not the SEM M above).
    X = treatment, M = mediator, Y = outcome, W = measured covariates.
    """

    treatment:  str = "X"
    mediator:   str = "M"
    outcome:    str = "Y"
    covariates: FrozenSet[str] = field(default_factory=frozenset)


def controlled_direct_effect(m: object) -> str:
    """CDE(m) = E[Y | do(X=1, M=m)] - E[Y | do(X=0, M=m)].  §2.

    CDE is a do-expression; identifiability is fully characterized by do-calculus.
    """
    return f"E[Y|do(X=1,M={m})] - E[Y|do(X=0,M={m})]"


def natural_direct_effect() -> str:
    """NDE = E[Y_{X=1, M_{X=0}}] - E[Y_{X=0}].  §2.

    NDE is counterfactual: it fixes M at the level it *would have* taken under X=0
    while transmitting X=1 directly to Y.  Robins & Greenland (1992); Pearl (2001).
    """
    return "E[Y_{X=1, M_{X=0}}] - E[Y_{X=0}]"


# ── Assumption sets A vs B for NDE identification (§2) ───────────────────────

@dataclass
class AssumptionSetA:
    """Pearl (2001) graphical conditions for identifying NDE.  §2.

    Covariate set W must satisfy:
      A-1: No W member is a descendant of X.
      A-2: W blocks all back-door paths from M to Y  (ignoring the X→M→Y path).
      A-3: W-specific effect of X on M is identifiable via do-calculus.
      A-4: W-specific joint effect of {X,M} on Y is identifiable via do-calculus.

    Key advantage over Set B: A-3 and A-4 invoke do-calculus, not just
    back-door adjustment, and two separate covariate sets may be used for
    the X→M and M→Y relationships (divide-and-conquer, §2.1).
    """

    w_set: FrozenSet[str]   # the measured covariate set W


@dataclass
class AssumptionSetB:
    """Imai, Keele & Yamamoto (2010) sequential ignorability conditions.  §2.

    Covariate set W must satisfy:
      B-1: No W member is a descendant of X.
      B-2: W blocks all back-door paths from X to M.
      B-3: W and X block all back-door paths from M to Y.

    B requires *the same* W for both relationships; this can open colliders
    and render NDE non-identifiable in cases where A succeeds (e.g., Fig. 2).
    """

    w_set: FrozenSet[str]


# ── Transportability (§3) ─────────────────────────────────────────────────────

@dataclass
class SelectionDiagram:
    """Encodes structural discrepancies between a source and target population.
    Definition 3, §3.

    D is G augmented with selection variables S_i → V_i whenever the mechanism
    for V_i differs between M (source Π) and M* (target Π*): fi ≠ fi* or P(Ui) ≠ P*(Ui).
    Absence of S → V means the mechanism is assumed invariant across populations.
    """

    base_dag:          CausalDAG
    selection_edges:   FrozenSet[tuple[str, str]]   # (S_i, V_i) extra edges


@dataclass
class TransportabilityProblem:
    """Decide whether a causal relation R from source Π can be used in target Π*.
    Definition 4, §3.

    R = P*(y | do(x), z) is transportable if it is uniquely computable from
    (P, P*, I) for any model inducing D, where I = interventional distributions of Π.

    do-calculus reduction goal: rewrite P(y | do(x), z, s) until S appears
    only as a conditioning variable in do-free terms.  Theorem 1, §3.
    """

    source_population: str          # Π
    target_population: str          # Π*
    selection_diagram: SelectionDiagram
    query:             str          # R = P*(y | do(x))


class TransportFormula(NamedTuple):
    """A derived transport formula combining source experiments with target observations.
    §3, eqs. (7)–(9).

    Example (Fig. 7a): P*(y|do(x)) = Σ_z P(y|do(x),z) P*(z)
      — reweight source experimental results by target age distribution.
    Example (Fig. 7c): P*(y|do(x)) = Σ_z P(y|z,x) P*(z|x)
      — pure observational estimand when Z is on the X→Y pathway.
    """

    formula:    str     # symbolic expression
    source_terms: tuple[str, ...]   # which quantities to take from Π
    target_terms: tuple[str, ...]   # which quantities to take from Π*


# ── Meta-synthesis (§4) ───────────────────────────────────────────────────────

@dataclass
class StudyPopulation:
    """One study Πk in a meta-synthesis problem.  §4.

    Each study is characterized by its own selection diagram Dk relative to
    target Π*.  Variables may be observed, unobserved, or randomized.
    """

    name:             str
    selection_diagram: SelectionDiagram
    measured:         FrozenSet[str]          # observed variables in this study
    randomized:       FrozenSet[str]          # variables under experimental control


@dataclass
class MetaIdentifiability:
    """R is meta-identifiable from {Π1,...,ΠK} to Π* iff it can be decomposed.
    Definition 5 + Theorem 2, §4.

    Theorem 2: R(Π*) is meta-identifiable if it decomposes into sub-relations
        Rk = P(Vk | do(Wk), Zk),   k = 1,...,K
    such that each Rk is transportable from some Dk.

    This reduces meta-synthesis to a set of transportability problems (§4).
    """

    target_relation:  str                        # R(Π*)
    studies:          Sequence[StudyPopulation]
    subrelations:     Sequence[tuple[str, str]]  # (Rk expression, source study name)


# ── Knowledge-guided domain adaptation (§4, final subsection) ────────────────

@dataclass
class DomainAdaptation:
    """Causal structure identifies which mechanisms are invariant across domains.  §4.

    Key insight: P*(V) can be partially re-learned by targeting only the mechanisms
    known to have changed (marked by S-nodes), leaving invariant mechanisms unchanged.
    This can drastically reduce the number of target-domain samples needed.
    """

    source_distribution:  str   # P(x,y,z) in source environment
    target_distribution:  str   # P*(x,y,z) in target environment
    changed_mechanisms:   FrozenSet[str]  # subset of V whose fi changed
    query:                str   # e.g. "P*(x|z)" — what we want to estimate in Π*


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sem_mutilation() -> None:
    # Illustrate do(X=x) mutilating a SEM: deleting f_X and setting X=x.
    sem = SEM(
        exogenous   = frozenset({"U_x", "U_y"}),
        endogenous  = frozenset({"X", "Y"}),
        functions   = {"X": lambda u: u, "Y": lambda x, u: x + u},
        parents     = {"X": frozenset({"U_x"}), "Y": frozenset({"X", "U_y"})},
    )
    intervention = Intervention(variable="X", value=1)
    # M_x: f_X is deleted, X is fixed to 1; only f_Y remains active.
    assert sem.endogenous == frozenset({"X", "Y"})
    assert intervention.value == 1


def test_example_dag_mutilation() -> None:
    # G_{X̄}: delete incoming arrows to X — used in Rule 1 and Rule 2 conditions.
    dag = CausalDAG(
        nodes = frozenset({"X", "Y", "Z", "W"}),
        edges = frozenset({("Z", "X"), ("X", "Y"), ("W", "Y")}),
    )
    g_xbar = dag.delete_incoming(frozenset({"X"}))
    # Arrow Z→X is removed; X→Y and W→Y survive.
    assert ("Z", "X") not in g_xbar.edges
    assert ("X", "Y") in g_xbar.edges


def test_example_rule2_action_observation_exchange() -> None:
    # Rule 2 converts do(Z) to observational Z when Y ⊥⊥ Z | X,W in G_{X̄Z}.
    # §1.2, eq. (4).  Here we just model the data structure of one derivation step.
    step = DoCalculusStep(
        rule         = 2,
        before       = "P(y|do(x),do(z),w)",
        after        = "P(y|do(x),z,w)",
        graph_used   = "G_{X̄Z}",
        independence = "Y ⊥⊥ Z | X,W in G_{X̄Z}",
    )
    assert step.rule == 2
    assert "do(z)" in step.before
    assert "do(z)" not in step.after


def test_example_assumption_set_a_vs_b() -> None:
    # Fig. 2: model with W2, W3 — satisfies A but violates B.  §2.1.
    set_a = AssumptionSetA(w_set=frozenset({"W2", "W3"}))
    set_b = AssumptionSetB(w_set=frozenset({"W2", "W3"}))
    # Under A, we adjust for W2 in X→M and W3 in M→Y separately.
    # Under B, simultaneous adjustment opens X→W3↔W2←M colliders, blocking identification.
    assert set_a.w_set == set_b.w_set   # same set, but A allows split application


def test_example_nde_estimand() -> None:
    # NDE estimand for Fig. 2 (divide-and-conquer, §2.1), eq. (6):
    # NDE = Σ_{m,w2,w3} P(W2=w2,W3=w3)
    #         [E(Y|X=1,M=m,W3=w3) - E(Y|X=0,M=m,W3=w3)] P(M=m|X=0,W2=w2)
    nde_expr = (
        "Σ_{m,w2,w3} P(W2,W3) "
        "[E(Y|X=1,M=m,W3) - E(Y|X=0,M=m,W3)] P(M=m|X=0,W2)"
    )
    assert "W2" in nde_expr and "W3" in nde_expr


def test_example_selection_diagram() -> None:
    # Fig. 7(a): LA vs NYC differ in age (Z) distribution.
    # S → Z marks the discrepancy.  §3, Definition 3.
    base_dag = CausalDAG(
        nodes = frozenset({"X", "Y", "Z"}),
        edges = frozenset({("Z", "X"), ("Z", "Y"), ("X", "Y")}),
    )
    diagram = SelectionDiagram(
        base_dag        = base_dag,
        selection_edges = frozenset({("S_Z", "Z")}),   # only age distribution differs
    )
    assert ("S_Z", "Z") in diagram.selection_edges


def test_example_transport_formula_fig7a() -> None:
    # Fig. 7(a) transport formula: P*(y|do(x)) = Σ_z P(y|do(x),z) P*(z).  Eq. (7).
    # Reweight LA experimental results by NYC age distribution.
    tf = TransportFormula(
        formula      = "Σ_z P(y|do(x),z) P*(z)",
        source_terms = ("P(y|do(x),z)",),
        target_terms = ("P*(z)",),
    )
    assert "P*(z)" in tf.formula


def test_example_transport_formula_fig7c() -> None:
    # Fig. 7(c): Z is a biomarker on X→Y path.  P*(y|do(x)) = Σ_z P(y|z,x) P*(z|x).
    # Eq. (9) — purely observational estimand despite starting with a do-expression.
    tf = TransportFormula(
        formula      = "Σ_z P(y|z,x) P*(z|x)",
        source_terms = ("P(y|z,x)",),
        target_terms = ("P*(z|x)",),
    )
    assert "do" not in tf.formula   # do-operator was eliminated entirely


def test_example_meta_synthesis_theorem2() -> None:
    # Theorem 2: R(Π*) = Σ_z P*(y|x,z) P*(z) decomposes into sub-relations,
    # each transportable from a distinct study in Fig. 8.  §4.
    study_g = StudyPopulation(
        name             = "8g",
        selection_diagram = SelectionDiagram(
            CausalDAG(frozenset({"X","Y","Z","W"}), frozenset()),
            frozenset(),   # no S-nodes: 8(g) population ≈ target
        ),
        measured    = frozenset({"X", "Y", "Z", "W"}),
        randomized  = frozenset({"X"}),
    )
    meta = MetaIdentifiability(
        target_relation = "P*(y|do(x))",
        studies         = [study_g],
        subrelations    = [("P*(y|x,z)", "8g"), ("P*(z)", "target")],
    )
    assert len(meta.subrelations) == 2


def test_example_domain_adaptation() -> None:
    # Chain X→Y→Z with only P*(y|x) changed.  §4 (knowledge-guided domain adaptation).
    # We can estimate P*(x|z) without measuring Z in the target, using:
    # P*(x,y,z) = P(x) P*(y|x) P(z|y)
    adaptation = DomainAdaptation(
        source_distribution = "P(x,y,z) = P(x)P(y|x)P(z|y)",
        target_distribution = "P*(x,y,z) = P(x)P*(y|x)P(z|y)",
        changed_mechanisms  = frozenset({"Y"}),   # only f_Y changed
        query               = "P*(x|z)",
    )
    assert "Y" in adaptation.changed_mechanisms


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: completeness proofs (Shpitser & Pearl 2006; Huang & Valtorta 2006) — mathematical existence arguments; code adds no insight
# uncovered: ID algorithm (Tian & Pearl 2002; Shpitser & Pearl 2006) — polynomial-time procedure for constructing estimators; would require full graph traversal implementation beyond this paper's focus
# uncovered: front-door criterion derivation — invoked in §2.2 as a known result (Pearl 1995); not re-derived here
# uncovered: Bareinboim & Pearl (2012b) completeness for transportability — follow-on result cited but not developed in this paper
# uncovered: z-identifiability (Bareinboim & Pearl 2012a) — converting do(x) to do(z) when Z is more accessible; brief mention in Conclusions only
# uncovered: optimal pooling / sample-size weighting in meta-synthesis — open problem noted in §4; no formula given in the paper
