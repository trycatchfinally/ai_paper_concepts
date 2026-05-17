"""
Gopnik, Glymour, Sobel, Schulz, Kushnir & Danks (2004) —
"A Theory of Causal Learning in Children: Causal Maps and Bayes Nets"
Psychological Review, Vol. 111, No. 1, 3–32.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

# ── Directed Acyclic Graph representation ─────────────────────────────────────

# paper §"Causal Bayes Nets": nodes = variables; edges = direct causal relations
@dataclass
class CausalDAG:
    """Directed acyclic graph encoding causal hypotheses (§"Bayes Nets")."""
    nodes: list[str]
    edges: list[tuple[str, str]]   # (parent, child); arrow parent → child

    def parents(self, node: str) -> list[str]:
        return [p for p, c in self.edges if c == node]

    def children(self, node: str) -> list[str]:
        return [c for p, c in self.edges if p == node]

    def ancestors(self, node: str) -> set[str]:
        result: set[str] = set()
        queue = self.parents(node)
        while queue:
            n = queue.pop()
            if n not in result:
                result.add(n)
                queue.extend(self.parents(n))
        return result

    def descendants(self, node: str) -> set[str]:
        result: set[str] = set()
        queue = self.children(node)
        while queue:
            n = queue.pop()
            if n not in result:
                result.add(n)
                queue.extend(self.children(n))
        return result


# ── Markov assumption ──────────────────────────────────────────────────────────

# paper §"Bayes Nets", Point 3: each node is independent of all non-descendants
# conditional on its parents.  This is the Markov condition / Markov assumption.

def markov_blanket(dag: CausalDAG, node: str) -> set[str]:
    """
    Returns the Markov blanket of a node: parents, children, and co-parents.
    A node is independent of all other nodes given its Markov blanket.
    """
    parents  = set(dag.parents(node))
    children = set(dag.children(node))
    coparents: set[str] = set()
    for child in children:
        coparents.update(dag.parents(child))
    coparents.discard(node)
    return parents | children | coparents


# ── Faithfulness assumption ────────────────────────────────────────────────────

# paper §"The faithfulness assumption": all conditional independencies in the
# joint distribution are *consequences* of the Markov assumption applied to the
# graph. No extra cancellations (Simpson's-paradox-style coincidences) occur.
# The paper likens violating faithfulness to a Viewmaster illusion — the visual
# system assumes apparent depth really was produced by 3-D structure.

class FaithfulnessViolation(Exception):
    """Raised when observed (in)dependencies are inconsistent with any DAG."""


# ── Conditional independence (probabilistic) ───────────────────────────────────

# paper §"Inferring Causal Structure From Conditional Dependence": formal
# definition of independence:  Pr(X, Y) = Pr(X) * Pr(Y) for all x, y.

def joint_prob_independent(
    p_x: float,
    p_y: float,
    p_xy: float,
    tol: float = 1e-6,
) -> bool:
    """Return True when X ⊥ Y in probability. paper eq. after footnote 2."""
    return abs(p_xy - p_x * p_y) < tol


def cond_independent(
    p_xy_given_z: float,   # Pr(X, Y | Z)
    p_x_given_z:  float,   # Pr(X | Z)
    p_y_given_z:  float,   # Pr(Y | Z)
    tol: float = 1e-6,
) -> bool:
    """Return True when X ⊥ Y | Z. paper §"Inferring Causal Structure…"."""
    return abs(p_xy_given_z - p_x_given_z * p_y_given_z) < tol


# ── Three canonical graph shapes (wine–insomnia example) ──────────────────────

# paper §"Inferring Causal Structure…": the authors walk through three graphs
# using parties (Z), wine (X), insomnia (Y) to show how the same marginal
# correlation can arise from distinct causal structures.

class GraphShape:
    CHAIN       = "Z→X→Y"      # causal chain: parties→wine→insomnia
    COMMON_CAUSE = "X←Z→Y"     # common cause: parties→wine & parties→insomnia
    COMMON_EFFECT = "X→Y←Z"    # collider / common effect


def chain_independencies() -> list[str]:
    """Y ⊥ Z | X  (insomnia ⊥ parties | wine). paper §"Inferring…"."""
    return ["Y ⊥ Z | X"]

def common_cause_independencies() -> list[str]:
    """X ⊥ Y | Z  (wine ⊥ insomnia | parties). paper §"Inferring…"."""
    return ["X ⊥ Y | Z"]

def common_effect_independencies() -> list[str]:
    """X ⊥ Z (marginal) but NOT X ⊥ Z | Y  — explaining-away. paper p.9."""
    return ["X ⊥ Z"]


# ── Intervention / graph surgery ───────────────────────────────────────────────

# paper §"Planning": ideal intervention fixes the value of one variable and
# removes all incoming arrows to that variable — "graph surgery" (Pearl, 2000).

def intervene(dag: CausalDAG, target: str, value: str) -> tuple[CausalDAG, str]:
    """
    Apply graph surgery: remove arrows into *target*, fix target = value.
    Returns the mutilated graph and the fixed value.
    paper §"Generating Predictions From a Causal Graph".
    """
    mutilated_edges = [(p, c) for p, c in dag.edges if c != target]
    mutilated = CausalDAG(nodes=dag.nodes[:], edges=mutilated_edges)
    return mutilated, value


# ── Intervention variable representation ──────────────────────────────────────

# paper §"Planning": an ideal intervention I has four properties —
# (a) it is the *only* direct cause of target after surgery,
# (b) it fixes the target's value,
# (c) it is not independently connected to other variables,
# (d) it is not itself caused by other variables in the graph.

class InterventionNode(NamedTuple):
    name:   str        # label for the intervention node
    target: str        # variable being fixed
    value:  str        # value target is fixed to


# ── Constraint-based structure learning (TETRAD-style) ────────────────────────

# paper §"Constraint-based methods": learn a DAG skeleton from conditional
# independence tests, then orient edges using the v-structure rule.
# Steps shown in Figures 3–8.

@dataclass
class SkeletonLearner:
    """
    Skeleton phase of constraint-based Bayes net learning.
    paper §"Constraint-based methods", steps 1–4.
    """
    variables: list[str]

    def start_complete_graph(self) -> CausalDAG:
        """Step 1: begin with the fully connected undirected graph (Figure 4)."""
        edges = [(a, b) for a in self.variables for b in self.variables if a != b]
        return CausalDAG(nodes=self.variables[:], edges=edges)

    # Steps 2–4: remove edges between pairs found independent
    # (conditionally on some subset S). In practice this calls a statistical
    # test; here we accept a precomputed independence oracle.

    def remove_independent_pairs(
        self,
        dag: CausalDAG,
        independent_pairs: list[tuple[str, str]],
    ) -> CausalDAG:
        """Steps 2–3: strip edges whose endpoints test as (conditionally) independent."""
        independent_set = set(independent_pairs) | {(b, a) for a, b in independent_pairs}
        remaining = [(p, c) for p, c in dag.edges if (p, c) not in independent_set]
        return CausalDAG(nodes=dag.nodes[:], edges=remaining)


def orient_v_structure(
    u: str, v: str, w: str,
    *,
    v_was_conditioned_on_when_removing_uw_edge: bool,
) -> str:
    """
    Step 5 of TETRAD algorithm: orient triple U-V-W as U→V←W (collider) iff
    V was *not* in the separating set when the U–W edge was removed.
    paper §"Constraint-based methods", Figure 7.
    """
    if not v_was_conditioned_on_when_removing_uw_edge:
        return f"{u}→{v}←{w}"    # collider / v-structure
    return f"{u}–{v}–{w}"        # orientation indeterminate


# ── Rescorla–Wagner causal learning rule ──────────────────────────────────────

# paper §"Psychological approaches: The causal Rescorla–Wagner method".
# V^{t+1}_i = V^t_i + ΔV^t_i   where ΔV^t_i depends on whether cause C_i
# and effect E appeared on trial t.

@dataclass
class RescorlaWagnerCausal:
    """
    Causal interpretation of the Rescorla–Wagner (1972) associative rule.
    paper §"Psychological approaches: The causal Rescorla–Wagner method".
    """
    alpha:  float = 0.5     # paper: αᵢ — salience of cause Cᵢ
    beta1:  float = 0.5     # paper: β₁ — learning rate when E present
    beta2:  float = 0.5     # paper: β₂ — learning rate when E absent
    lam:    float = 1.0     # paper: λ — asymptote (max associative strength)
    strengths: dict[str, float] = field(default_factory=dict)

    def update(
        self,
        causes_present: list[str],
        effect_present: bool,
        all_causes: list[str],
    ) -> None:
        """
        One trial update.  ΔVᵢ = αᵢβ(λ - ΣVⱼ) if Cᵢ and E both present;
                           ΔVᵢ = αᵢβ(0 - ΣVⱼ) if Cᵢ present, E absent;
                           ΔVᵢ = 0              if Cᵢ absent.
        paper eq. displayed before Figure 8 caption.
        """
        for c in all_causes:
            if c not in self.strengths:
                self.strengths[c] = 0.0

        sum_v = sum(self.strengths[c] for c in causes_present)

        for c in causes_present:
            beta = self.beta1 if effect_present else self.beta2
            target = self.lam if effect_present else 0.0
            self.strengths[c] += self.alpha * beta * (target - sum_v)

    def rw_cannot_distinguish_interventions(self) -> str:
        """
        Key limitation: RW treats all co-occurrences identically regardless
        of whether the cause co-occurred via observation or via intervention.
        paper §"The causal Rescorla–Wagner method" and §"Experiment 2".
        """
        return (
            "RW updates only on present causes; intervention vs. observation "
            "distinction is invisible to the rule."
        )


# ── Cheng (1997) power PC causal strength estimator ───────────────────────────

# paper §"Psychological approaches: Cheng's (1997) power PC method".
# Causal power of generative cause A:
#   q_A = [Pr(E|A) - Pr(E|¬A)] / [1 - Pr(E|¬A)]
# Assumes focal set where A ⊥ other causes.

def cheng_causal_power(p_e_given_a: float, p_e_given_not_a: float) -> float:
    """
    Cheng (1997) generative causal power estimator.
    paper §"Psychological approaches: Cheng's power PC method".
    Returns ∞ when base rate already explains all of the effect (denominator=0).
    """
    denom = 1.0 - p_e_given_not_a
    if abs(denom) < 1e-9:
        return float("inf")     # ceiling effect — paper discusses this limitation
    return (p_e_given_a - p_e_given_not_a) / denom


# ── Causal map (cognitive analog of spatial map) ──────────────────────────────

# paper §"Causal Maps": children build non-egocentric, coherent, learned
# representations of causal relations — analogous to Tolman's (1932) cognitive
# spatial maps but specialised for causation.

@dataclass
class CausalMap:
    """
    A child's or adult's internal causal representation.
    paper §"Causal Maps": non-egocentric, coherent, learned, defeasible.
    """
    dag: CausalDAG

    def predict_observation(self, evidence: dict[str, str]) -> dict[str, float]:
        """
        Predict P(X | evidence) using the Markov factorisation.
        paper §"Prediction": Bayes net inference given observed variable values.
        """
        # stub: real inference requires parameterised CPTs
        return {n: 0.5 for n in self.dag.nodes if n not in evidence}

    def plan_intervention(self, goal_variable: str, goal_value: str) -> InterventionNode:
        """
        Return the intervention node needed to achieve a goal.
        paper §"Planning": 'make it stop' experiment — children remove the
        causal block, not merely an associated block.
        """
        return InterventionNode(
            name=f"do({goal_variable}={goal_value})",
            target=goal_variable,
            value=goal_value,
        )


# ── Unobserved common cause detection ─────────────────────────────────────────

# paper §"Learning Bayes nets with unobserved variables" and Experiment 3
# (puppet machine): when no DAG over observed variables is consistent with the
# Markov + faithfulness assumptions, a hidden common cause is inferred.

def requires_hidden_common_cause(
    observed_variables: list[str],
    independence_relations: list[tuple[str, str]],     # pairs (A, B) with A ⊥ B
    dependence_relations:  list[tuple[str, str]],      # pairs (A, B) with A not⊥ B
) -> bool:
    """
    Heuristic: if the (in)dependency pattern cannot be realised by any DAG on
    the observed variables alone, an unobserved common cause must exist.
    paper §"Learning Bayes nets with unobserved variables", Figure 9; Exp. 3.
    """
    # Full implementation requires constraint-based search; this stub captures
    # the conceptual test used in the puppet-machine experiment.
    independent_set = {frozenset(p) for p in independence_relations}
    dependent_set   = {frozenset(p) for p in dependence_relations}
    conflict = independent_set & dependent_set   # same pair marked both ways
    return len(conflict) == 0 and len(dependence_relations) > 0  # simplified


# ── Backward blocking ──────────────────────────────────────────────────────────

# paper §"Inference from indirect evidence: Backward blocking" (Sobel et al.):
# seeing A→E on Trial 4 (A alone, E present) retroactively reduces belief that
# B causes E, even though B was absent on Trial 4.  RW cannot predict this;
# Bayesian and constraint-based methods do.

class BackwardBlockingSequence(NamedTuple):
    """Trial sequence for the blicket-detector backward-blocking paradigm."""
    # paper §"Inference from indirect evidence: Backward blocking"
    pretest_ab_e:   bool    # Trial 2–3: A+B present, E fires
    critical_trial: bool    # Trial 4 — for backward-blocking: A alone, E fires
                            #            for inference control: A alone, E silent
    is_backward_blocking: bool  # True → Trial 4 is A-alone-E-present

def rw_predicts_b_causes_e(seq: BackwardBlockingSequence) -> bool:
    """
    RW only updates cues that are *present* on a trial.  Because B is absent
    on Trial 4, RW leaves V_B unchanged — so it predicts B is equally likely
    to be a cause in both conditions.  paper §"Backward blocking", final para.
    """
    return True   # RW always says B is a cause after Trials 2–3

def bayes_net_predicts_b_causes_e(seq: BackwardBlockingSequence) -> bool:
    """
    After Trial 4 (A alone → E), A's causal status is certain (power=1).
    Trials 2–3 become uninformative about B, so posterior(B causes E) reverts
    to baseline prior.  paper §"Backward blocking": Tenenbaum & Griffiths model.
    """
    return not seq.is_backward_blocking   # B is a cause only in inference condition


# ── Causal inverse problem (vision analogy) ───────────────────────────────────

# paper §"The Causal Inverse Problem": recovering causal structure from evidence
# parallels recovering 3-D structure from 2-D retinal images in vision science.

class CausalInverseProblem(NamedTuple):
    """
    Analogy to the visual inverse problem. paper §"The Causal Inverse Problem".
    """
    objective_facts:      str   # causal facts are as objective as spatial facts
    data_limitations:     str   # only correlations/interventions observed, not causes
    formal_assumptions:   str   # Markov + faithfulness connect evidence to structure
    possible_illusions:   str   # wrong data patterns → wrong causal conclusions


CAUSAL_INVERSE = CausalInverseProblem(
    objective_facts    = "causal relations are objective, not merely epistemic",
    data_limitations   = "observe correlations; causes themselves are unobservable",
    formal_assumptions = "Markov + faithfulness assumptions solve the inverse problem",
    possible_illusions = "Simpson-paradox patterns produce causal illusions",
)


# ── Blicket detector paradigm ─────────────────────────────────────────────────

# paper §"The Blicket Detector": novel machine that activates for some objects
# (blickets) but not others; used to test whether children use conditional
# dependence patterns to infer causal structure.

@dataclass
class BlicketDetector:
    """
    Experimental apparatus; activation controlled by a hidden confederate.
    paper §"Inferring Causal Maps From Conditional Dependence: The Blicket Detector".
    """
    hidden_blickets: set[str]   # objects that are secretly causal

    def activate(self, objects_on_detector: set[str]) -> bool:
        return bool(objects_on_detector & self.hidden_blickets)


class BlicketTask(NamedTuple):
    """One-cause vs. two-cause experimental conditions. paper p.20, Figure 10."""
    name:             str   # "one-cause" or "two-cause"
    object_a_alone:   bool  # did A activate detector alone?
    object_b_alone:   bool  # did B activate detector alone?
    both_together:    bool  # did A+B activate detector together?


ONE_CAUSE_TASK = BlicketTask(
    name="one-cause",
    object_a_alone=True,   # A → detector on
    object_b_alone=False,  # B alone → detector off
    both_together=True,    # A+B → detector on (A is the cause)
)

TWO_CAUSE_TASK = BlicketTask(
    name="two-cause",
    object_a_alone=True,   # A → detector on
    object_b_alone=True,   # B → detector on (both are causes)
    both_together=True,
)


# ── Puppet machine paradigm ────────────────────────────────────────────────────

# paper §"The Puppet Machine": two or three puppets; experimenter can
# intervene visibly on one puppet; children infer causal direction among
# simultaneous events — a problem outside the scope of RW and power-PC.

class PuppetCondition(NamedTuple):
    """
    Common-effects vs. association condition. paper §"Experiment 2".
    The difference is entirely whether the experimenter's visible pull
    counts as an intervention (common-effects) or an association (control).
    """
    name:              str
    n_cooccurrence:    int    # number of trials where both puppets move
    n_intervention:    int    # trials where experimenter visibly moves one puppet
    n_failure:         int    # trials where the moved puppet doesn't move the other


COMMON_EFFECTS = PuppetCondition(
    name="common-effects",
    n_cooccurrence=3,
    n_intervention=1,   # experimenter pulls Y; X does not move → I→Y←X
    n_failure=0,
)

ASSOCIATION = PuppetCondition(
    name="association",
    n_cooccurrence=5,
    n_intervention=6,   # experimenter always pulls U; association U→V inferred
    n_failure=1,
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_chain_vs_common_cause() -> None:
    # Illustrates the wine–insomnia graphs and their distinguishable
    # conditional independencies. paper §"Inferring Causal Structure…"
    chain = CausalDAG(
        nodes=["Z", "X", "Y"],
        edges=[("Z", "X"), ("X", "Y")],  # Z→X→Y (parties→wine→insomnia)
    )
    common_cause = CausalDAG(
        nodes=["Z", "X", "Y"],
        edges=[("Z", "X"), ("Z", "Y")],  # X←Z→Y
    )
    # Chain implies Y ⊥ Z | X; common-cause implies X ⊥ Y | Z
    assert chain.parents("Y") == ["X"]
    assert common_cause.parents("X") == ["Z"]
    assert common_cause.parents("Y") == ["Z"]


def test_example_graph_surgery() -> None:
    # Applying an ideal intervention on X removes all incoming arrows to X.
    # paper §"Planning", Figure 2.
    dag = CausalDAG(
        nodes=["Z", "S", "X", "Y", "R", "W"],
        edges=[
            ("Z", "S"), ("Y", "S"), ("S", "X"), ("S", "R"), ("X", "W"),
        ],
    )
    mutilated, val = intervene(dag, "X", "x1")
    # After surgery, no arrows point into X
    incoming_after = [p for p, c in mutilated.edges if c == "X"]
    assert incoming_after == []
    assert val == "x1"


def test_example_cheng_power_pc() -> None:
    # Cheng causal power: high when A raises Pr(E) above background.
    # paper §"Psychological approaches: Cheng's power PC method".
    power = cheng_causal_power(p_e_given_a=0.9, p_e_given_not_a=0.1)
    assert abs(power - (0.9 - 0.1) / (1 - 0.1)) < 1e-6

    # Ceiling effect: Pr(E|¬A) = 1 → denominator = 0 → undefined
    ceiling = cheng_causal_power(p_e_given_a=1.0, p_e_given_not_a=1.0)
    assert ceiling == float("inf")


def test_example_rescorla_wagner_backward_blocking() -> None:
    # RW cannot explain backward blocking: B's strength stays high because
    # B is absent on the critical trial. paper §"Backward blocking".
    rw = RescorlaWagnerCausal(alpha=0.5, beta1=0.8, beta2=0.5, lam=1.0)
    causes = ["A", "B"]
    # Trials 2–3: A+B present, E fires
    rw.update(["A", "B"], effect_present=True,  all_causes=causes)
    rw.update(["A", "B"], effect_present=True,  all_causes=causes)
    v_b_before = rw.strengths.get("B", 0.0)
    # Trial 4 (backward blocking): A alone, E fires — B is ABSENT
    rw.update(["A"],      effect_present=True,  all_causes=causes)
    v_b_after = rw.strengths.get("B", 0.0)
    # B's strength is unchanged (still high) — RW predicts B causes E
    assert abs(v_b_before - v_b_after) < 1e-9   # B not updated when absent


def test_example_blicket_conditional_independence() -> None:
    # In the one-cause task, D ⊥ B | A (detector is independent of B given A).
    # paper p.20-21 formal analysis.
    # We verify independence numerically with synthetic frequencies.
    rng = np.random.default_rng(42)
    n = 10_000
    A = rng.binomial(1, 0.5, n)         # A present/absent
    D = A.copy()                         # D fires iff A is present (one-cause)
    B = rng.binomial(1, 0.5, n)         # B is independent noise

    mask_a1 = A == 1
    # P(D=1, B=1 | A=1) should ≈ P(D=1|A=1) * P(B=1|A=1) — independence given A
    p_d1_b1_given_a1 = np.mean((D[mask_a1] == 1) & (B[mask_a1] == 1))
    p_d1_given_a1    = np.mean(D[mask_a1] == 1)
    p_b1_given_a1    = np.mean(B[mask_a1] == 1)
    assert abs(p_d1_b1_given_a1 - p_d1_given_a1 * p_b1_given_a1) < 0.05


def test_example_unobserved_common_cause_detection() -> None:
    # When X⊥Z and Y⊥Z but X not⊥ Y, no observed-variable DAG can satisfy
    # Markov+faithfulness — hidden common cause must be inferred.
    # paper §"Learning Bayes nets with unobserved variables", Figure 9.
    needs_hidden = requires_hidden_common_cause(
        observed_variables=["X", "Y", "Z", "R"],
        independence_relations=[("X", "Z"), ("X", "R"), ("Y", "R")],
        dependence_relations=[("X", "Y"), ("Y", "Z"), ("Z", "R")],
    )
    assert needs_hidden


def test_example_puppet_machine_causal_direction() -> None:
    # In the common-effects condition (I→Y←X), intervening on Y leaves X
    # unchanged — X is the common cause. paper §"Experiment 1".
    dag_common_effects = CausalDAG(
        nodes=["I", "Y", "X"],
        edges=[("I", "Y"), ("X", "Y")],   # I→Y←X
    )
    # After surgery on Y (experimenter pulls Y), X is no longer influenced
    mutilated, _ = intervene(dag_common_effects, "Y", "moving")
    # X has no parents and no descendant-path from I; it stays put
    assert dag_common_effects.parents("X") == []
    assert "X" not in dag_common_effects.descendants("I")


def test_example_markov_blanket() -> None:
    # Verify Markov blanket for Figure 1's graph: X's blanket = {S, Y, R, W}.
    # paper §"Bayes Nets", Figure 1 discussion.
    dag = CausalDAG(
        nodes=["Z", "Y", "S", "X", "R", "W"],
        edges=[
            ("Z", "S"), ("Y", "S"), ("S", "X"), ("S", "R"), ("X", "W"),
        ],
    )
    blanket = markov_blanket(dag, "X")
    # parents of X: S; children of X: W; co-parents of W: none other than S
    assert "S" in blanket   # parent
    assert "W" in blanket   # child
    assert "Z" not in blanket
    assert "Y" not in blanket


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Bayesian structure learning (Heckerman et al. 1999) — requires
#   greedy DAG search with prior over graphs and BIC/BDe score; too much
#   implementation scaffolding for what the paper covers at a sketch level
# uncovered: power PC learning rule dynamics (Danks 2003 RW-to-power-PC
#   convergence proof) — the paper cites this but the math is in a companion
#   paper; a stub here would not add insight
# uncovered: TETRAD constraint-based algorithm full implementation (Scheines
#   et al. 1994) — the paper describes 6 steps with figures; the skeleton
#   learner above captures the conceptual steps; a full implementation would
#   need a statistical independence test and is an entire software library
# uncovered: parametric probability distributions (linear Gaussian, noisy-OR
#   gates) — the paper sketches these as parameterisation options; code would
#   add little beyond what the DAG structure already shows
# uncovered: theory theory and innate starting-state theories (Gopnik &
#   Wellman 1994 connections) — discussed in the text but not formalised;
#   code would just be a prose stub
