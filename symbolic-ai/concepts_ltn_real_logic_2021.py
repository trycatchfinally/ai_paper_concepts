"""
Badreddine et al. (2021) — "Logic Tensor Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Callable

import numpy as np

# ── Real Logic: Grounding Semantics ───────────────────────────────────────────
# (§2 "Real Logic")
#
# In Real Logic, every symbol is *grounded* onto real-valued tensors:
#   - Constants   → fixed tensor in G(D)   (e.g. an image embedding)
#   - Variables   → sequence of tensors    (e.g. a batch of examples)
#   - Functions   → tensor-valued maps     (e.g. a neural network layer)
#   - Predicates  → map to value in [0,1]  (e.g. a neural classifier output)
#
# "G associates a tensor of real numbers to any term of L, and a real number
#  in the interval [0,1] to any formula φ." (§2.2)

TruthValue   = float   # ∈ [0, 1] — degree of truth in Real Logic
Grounding    = np.ndarray
GroundingFn  = Callable[[np.ndarray], TruthValue]


def ground_constant(features: np.ndarray) -> Grounding:
    """G(c): ground a constant symbol onto its feature vector (§2.2.1)."""
    return features.copy()


def ground_predicate_nn(
    weight: np.ndarray,
    bias: np.ndarray,
) -> GroundingFn:
    """
    G(p): parametric grounding for a predicate (§3.1.1 "Parametric definition").

    The predicate p(x) is grounded by a neural network Gθ(p) : R^d → [0,1].
    Here we use a simple single-layer sigmoid classifier for illustration.
    """
    def predict(x: np.ndarray) -> TruthValue:
        logit = float(np.dot(weight, x)) + float(bias.flat[0])
        return float(1.0 / (1.0 + math.exp(-logit)))
    return predict


# ── Stable Product Real Logic: Connectives and Quantifiers ────────────────────
# (§2.4 "Stable Product Real Logic")
#
# van Krieken et al. (2021) showed product configuration is best for gradient
# descent.  Stable variants avoid vanishing/exploding gradients at edge cases.

EPS = 1e-6   # ε in the projections π_0 and π_1


def pi_0(a: float) -> float:
    """π_0(a) = (1-ε)·a + ε  — shifts 0 away from the boundary (§2.4)."""
    return (1.0 - EPS) * a + EPS


def pi_1(a: float) -> float:
    """π_1(a) = (1-ε)·a  — shifts 1 away from boundary (§2.4)."""
    return (1.0 - EPS) * a


def stable_and(a: float, b: float) -> float:
    """T'_P(a,b) = π_0(a)·π_0(b)  — stable product t-norm (§2.4)."""
    return pi_0(a) * pi_0(b)


def stable_or(a: float, b: float) -> float:
    """S'_P(a,b) = π_1(a) + π_1(b) - π_1(a)·π_1(b)  — stable dual t-conorm (§2.4)."""
    pa, pb = pi_1(a), pi_1(b)
    return pa + pb - pa * pb


def stable_not(a: float) -> float:
    """N_S(a) = 1 - a  — standard negation (§2.4)."""
    return 1.0 - a


def stable_implies(a: float, b: float) -> float:
    """I_R(a,b) = 1 - a + a·b  — Reichenbach implication (§2.4)."""
    return 1.0 - a + a * b


# ── Aggregators for Quantifiers ───────────────────────────────────────────────
# (§2.4 "Aggregators for ∀ and ∃")

def pmean(values: list[float], p: float = 2.0) -> float:
    """
    A_pM(a_1,...,a_n) — generalized mean; approximates ∃ (existential) (§2.4).

    Higher p → closer to max operator (strict existential).
    Used to aggregate D-quantified sub-formula truth values.
    """
    if not values:
        return 0.0   # empty semantics: D returns 0
    powered = [v ** p for v in values]
    return float((sum(powered) / len(powered)) ** (1.0 / p))


def pmean_error(values: list[float], p: float = 2.0) -> float:
    """
    A_pME(a_1,...,a_n) — generalized mean of deviation from 1 (§2.4).

    Approximates ∀ (universal quantifier); higher p → closer to min operator.
    "1 - RMSE(a, 1)" interpretation when p=2.
    """
    if not values:
        return 1.0   # empty semantics: ∀ returns 1
    errors = [(1.0 - v) ** p for v in values]
    return float(1.0 - (sum(errors) / len(errors)) ** (1.0 / p))


# ── Grounding Connectives over Batches ────────────────────────────────────────
# (§2.2.3 "Connectives and Quantifiers" — element-wise application)

def ground_conjunction(phi: list[float], psi: list[float]) -> list[float]:
    """
    G(φ ∧ ψ) — element-wise product t-norm over two truth-value tensors (§2.2.3).

    Handles the case where φ and ψ may have different free variables; here
    we illustrate the 1-D case where both have identical variables.
    """
    assert len(phi) == len(psi)
    return [stable_and(a, b) for a, b in zip(phi, psi)]


def ground_implication(phi: list[float], psi: list[float]) -> list[float]:
    """G(φ → ψ) — element-wise Reichenbach implication (§2.2.3)."""
    assert len(phi) == len(psi)
    return [stable_implies(a, b) for a, b in zip(phi, psi)]


def ground_forall(formula_values: list[float], p: float = 2.0) -> float:
    """
    G(∀x φ(x)) — aggregate over all instances of x using A_pME (§2.2.3).

    The aggregation reduces the variable axis, returning a scalar truth value.
    """
    return pmean_error(formula_values, p=p)


def ground_exists(formula_values: list[float], p: float = 2.0) -> float:
    """G(∃x φ(x)) — aggregate over all instances of x using A_pM (§2.2.3)."""
    return pmean(formula_values, p=p)


# ── Satisfiability and Learning ────────────────────────────────────────────────
# (§3.1.4 "Satisfiability" and §3.2 "Learning")

def sat_agg(formula_truths: list[float]) -> float:
    """
    SatAgg(K, Gθ) — aggregate truth values of all formulas in knowledge base K (§3.1.4).

    The paper uses mean aggregation as default SatAgg.  Learning maximises SatAgg.
    """
    if not formula_truths:
        return 1.0
    return sum(formula_truths) / len(formula_truths)


def learning_objective(
    kb_formulas: list[float],
    params_l2: float = 0.0,
    lam: float = 1e-4,
) -> float:
    """
    θ* = arg max_θ SatAgg(φ∈K: Gθ(φ)) - λ·R(θ)  (§3.2 "Learning")

    Returns the negative of the objective (for minimization via gradient descent).
    params_l2 is the L2 regularization term: Σ θ².
    """
    sat = sat_agg(kb_formulas)
    return -(sat - lam * params_l2)


# ── Reasoning by Refutation ───────────────────────────────────────────────────
# (§3.4.2 "Reasoning by optimization — Proof by Refutation")

def refutation_objective(
    kb_sat: float,
    formula_truth: float,
    q: float = 0.9,
    alpha: float = 0.5,
    beta: float = 2.0,
) -> float:
    """
    Soft constraint objective for proving logical consequence by refutation (§3.4.2).

    Seeks a grounding that satisfies KB but falsifies φ.  If no such grounding
    exists, φ is a q-logical consequence.
    penalty(Gθ, q) = elu(α, β·(q - Gθ(K))) using Tensorflow's ELU.
    """
    kb_deficit = q - kb_sat
    if kb_deficit > 0:
        penalty = beta * kb_deficit          # linear: KB not satisfied enough
    else:
        penalty = -alpha * (math.exp(kb_deficit) - 1)  # ELU: near-zero when OK
    # Objective: minimize formula truth while penalizing unsatisfied KB
    return -formula_truth + penalty


def is_logical_consequence(
    kb_sat_star: float,
    formula_truth_star: float,
    q: float = 0.9,
) -> bool:
    """
    Determine logical consequence from the optimized refutation search (§3.4.2).

    If G*(K) < q: all groundings violate KB → φ is vacuously a consequence.
    If G*(K) ≥ q and G*(φ) ≥ q: refutation failed → φ holds.
    If G*(K) ≥ q and G*(φ) < q: counterexample found → φ does not hold.
    """
    if kb_sat_star < q:
        return True   # KB cannot be satisfied; φ consequence by default
    return bool(formula_truth_star >= q)


# ── Multi-Label Classification with Constraints ────────────────────────────────
# (§4.1 "Binary Classification" and §4 task illustrations)

def classify_with_constraint(
    classifier_a: GroundingFn,
    positive_examples: np.ndarray,     # G(x+): positive training instances
    negative_examples: np.ndarray,     # G(x-): negative training instances
    p_quant: float = 2.0,
) -> dict[str, float]:
    """
    LTN binary classification (§4.1).

    Axioms (Real Logic):
        ∀x+ A(x+)    — all positive examples are true for A
        ∀x- ¬A(x-)   — all negative examples are false for A

    Returns a dict of formula truth values that would be maximised during training.
    """
    pos_truths = [classifier_a(x) for x in positive_examples]
    neg_truths = [stable_not(classifier_a(x)) for x in negative_examples]
    return {
        "forall_x_pos_A": ground_forall(pos_truths, p=p_quant),  # ∀x+ A(x+)
        "forall_x_neg_notA": ground_forall(neg_truths, p=p_quant),  # ∀x- ¬A(x-)
    }


# ── Diagonal Quantification ───────────────────────────────────────────────────
# (§2.2.3 "Diagonal quantification")

def diag_forall(
    formula_over_pairs: Callable[[np.ndarray, np.ndarray], float],
    xs: np.ndarray,   # G(x): k instances
    ys: np.ndarray,   # G(y): k instances (same k)
    p: float = 2.0,
) -> float:
    """
    @Diag(x, y) φ(x, y) — quantify over (x_i, y_i) pairs only (§2.2.3).

    Used for supervised learning: @Diag(sample, label) p(sample, label).
    Avoids computing k×k combinations; only the k diagonal pairs are evaluated.
    """
    assert len(xs) == len(ys), "Diag quantification requires equal instance counts"
    pair_truths = [formula_over_pairs(xs[i], ys[i]) for i in range(len(xs))]
    return ground_forall(pair_truths, p=p)


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_stable_product_operators() -> None:
    """Verify boundary stability of stable product operators."""
    # Without stability: T_P(0, 0) = 0 — fine; but gradients vanish
    # With stability: T'_P(0, 0) > 0
    result = stable_and(0.0, 0.0)
    assert result > 0.0, "Stable AND must be > 0 at (0,0)"
    result_or = stable_or(1.0, 1.0)
    assert result_or < 1.0, "Stable OR must be < 1 at (1,1)"


def test_connective_semantics() -> None:
    # Implications: if a=1, b=1 → 1; if a=1, b=0 → 0; if a=0 → 1
    assert stable_implies(0.0, 0.0) > 0.9
    assert stable_implies(1.0, 0.0) < 0.1
    assert stable_not(0.0) == 1.0
    assert stable_not(1.0) == 0.0


def test_quantifier_aggregators() -> None:
    vals = [0.8, 0.9, 0.7]
    # ∀ (pmean_error): returns 1 - generalized_mean_of_errors; always ≤ arithmetic mean
    univ = ground_forall(vals)
    exist = ground_exists(vals)
    # Universal must be ≤ arithmetic mean (p=2 penalises outliers from 1)
    arithmetic_mean = sum(vals) / len(vals)
    assert univ <= arithmetic_mean + 1e-9
    # Existential must be ≥ arithmetic mean (p=2 rewards outliers toward 1)
    assert exist >= arithmetic_mean - 1e-9
    assert 0.0 <= univ <= 1.0
    assert 0.0 <= exist <= 1.0


def test_satisfiability_and_learning() -> None:
    kb_truths = [0.9, 0.85, 0.95]
    sat = sat_agg(kb_truths)
    assert math.isclose(sat, sum(kb_truths) / 3, rel_tol=1e-5)
    loss = learning_objective(kb_truths, params_l2=0.1, lam=1e-4)
    assert loss < 0.0  # negative because we're maximising satisfaction


def test_refutation_reasoning() -> None:
    # High KB sat + high formula truth → consequence holds
    assert is_logical_consequence(kb_sat_star=0.95, formula_truth_star=0.92)
    # High KB sat + low formula truth → counterexample found → not consequence
    assert not is_logical_consequence(kb_sat_star=0.95, formula_truth_star=0.5)
    # KB not satisfiable → vacuously a consequence
    assert is_logical_consequence(kb_sat_star=0.5, formula_truth_star=0.0, q=0.9)


def test_binary_classification() -> None:
    rng = np.random.default_rng(42)
    dim = 4
    w = rng.standard_normal(dim)
    b = np.array([0.0])
    clf = ground_predicate_nn(w, b)

    pos = rng.standard_normal((5, dim))
    neg = rng.standard_normal((5, dim))
    truths = classify_with_constraint(clf, pos, neg)
    assert "forall_x_pos_A" in truths
    assert 0.0 <= truths["forall_x_pos_A"] <= 1.0


def test_diagonal_quantification() -> None:
    rng = np.random.default_rng(0)
    xs = rng.standard_normal((4, 3))
    ys = rng.standard_normal((4, 3))
    # Trivial cosine similarity formula
    def cosine_sim(x: np.ndarray, y: np.ndarray) -> float:
        nx = float(np.linalg.norm(x))
        ny = float(np.linalg.norm(y))
        if nx == 0 or ny == 0:
            return 0.0
        return float(np.dot(x, y) / (nx * ny)) * 0.5 + 0.5  # map to [0,1]
    result = diag_forall(cosine_sim, xs, ys)
    assert 0.0 <= result <= 1.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: TensorFlow 2 LTN library implementation — requires TF2 dependency
# uncovered: guarded quantifier mask computation — non-differentiable Boolean mask; conceptually shown in code comments
# uncovered: embedding learning task (§4.6) — requires full optimization loop
# uncovered: semi-supervised and regression tasks (§4.3, §4.4) — illustrative only; full versions need data
# uncovered: refutation search optimization loop (§3.4.2 penaltyELU) — requires gradient-based optimizer
