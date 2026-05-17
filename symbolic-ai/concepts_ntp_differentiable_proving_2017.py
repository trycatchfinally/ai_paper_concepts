"""
Rocktäschel & Riedel (2017) — "End-to-End Differentiable Proving"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Optional, Sequence
import numpy as np

# ── Symbol Embeddings ─────────────────────────────────────────────────────────

def rbf_kernel(a: np.ndarray, b: np.ndarray, mu: float) -> float:
    """Differentiable unification score between two symbol vectors (§3.1).

    Replaces symbolic equality check with a continuous similarity measure.
    mu controls sensitivity; paper uses mu = sqrt(1/2) so that identical
    vectors score 1.0 and orthogonal vectors score near 0.
    """
    diff = a - b
    # RBF kernel: exp(-||a - b||^2 / mu)
    return float(np.exp(-float(np.dot(diff, diff)) / mu))


def init_embeddings(n_symbols: int, k: int, seed: int = 0) -> np.ndarray:
    """Xavier-initialised symbol embedding matrix θ ∈ R^{|Z| × k} (Appendix E).

    Rows are indexed by symbol vocabulary index.
    """
    rng = np.random.default_rng(seed)
    limit = math.sqrt(6.0 / (n_symbols + k))  # Xavier uniform
    return rng.uniform(-limit, limit, size=(n_symbols, k))


# ── Proof State ───────────────────────────────────────────────────────────────

class ProofState:
    """Tuple (ψ, ρ) tracking substitutions and partial proof score (§3).

    ψ: substitution set mapping variable symbols to constant indices
    rho: current proof success score (starts at 1.0, only decreases)
    """
    def __init__(self, substitutions: dict[str, int], score: float) -> None:
        self.substitutions = substitutions   # ψ — variable → constant index
        self.score = score                   # ρ — continuous proof success ∈ [0, 1]

    def copy(self) -> "ProofState":
        return ProofState(dict(self.substitutions), self.score)


# ── Unify Module ──────────────────────────────────────────────────────────────

FAIL = None  # sentinel returned when unification fails (§3.1)

def unify(
    goal_terms: Sequence[Optional[str]],   # terms from the goal atom; None = variable placeholder
    head_terms: Sequence[Optional[str]],   # terms from the rule head
    state: ProofState,
    embeddings: np.ndarray,
    symbol_index: dict[str, int],      # maps symbol name → row in embeddings
    variables: set[str],               # set of variable symbol names (uppercase by convention)
    mu: float = math.sqrt(0.5),
) -> Optional[ProofState]:
    """unify_θ module: updates substitution set and multiplies proof score (§3.1).

    Pattern-matches element by element:
      - Variable in goal  → add substitution to ψ; no score update
      - Two non-variables → compute RBF similarity; multiply into score
      - Arity mismatch    → return FAIL
    """
    if len(goal_terms) != len(head_terms):
        return FAIL

    new_state = state.copy()

    for g, h in zip(goal_terms, head_terms):
        if g is None or g in variables:
            # g is a variable: bind to h's symbol (substitute)
            var_name = g if g is not None else "_"
            if h is not None and h not in variables:
                if var_name in new_state.substitutions:
                    # Cycle detection: variable already bound (§3.1 footnote)
                    if new_state.substitutions[var_name] != symbol_index.get(h, -1):
                        return FAIL
                else:
                    new_state.substitutions[var_name] = symbol_index.get(h, -1)
        elif h is None or h in variables:
            # h is a variable: bind to g's constant
            if g not in variables:
                var_name = h if h is not None else "_"
                if var_name in new_state.substitutions:
                    if new_state.substitutions[var_name] != symbol_index.get(g, -1):
                        return FAIL
                else:
                    new_state.substitutions[var_name] = symbol_index.get(g, -1)
        else:
            # Both non-variable: compare via RBF kernel
            if g not in symbol_index or h not in symbol_index:
                return FAIL
            gi, hi = symbol_index[g], symbol_index[h]
            sim = rbf_kernel(embeddings[gi], embeddings[hi], mu)
            new_state.score = min(new_state.score, sim)  # min aggregation in proof chain

    return new_state


# ── OR / AND Modules ──────────────────────────────────────────────────────────

# Knowledge base: list of (head_atom, body_atoms) rules.
# A fact is a rule with empty body.
Atom = list[str]   # e.g. ["grandfatherOf", "ABE", "BART"]
Rule = tuple[Atom, list[Atom]]   # (head, [body atoms])
KB = list[Rule]


def apply_substitutions(atom: Atom, subs: dict[str, int], idx_to_sym: dict[int, str]) -> Atom:
    """substitute() helper: replace variables in an atom using current ψ (§3.3)."""
    result: Atom = []
    for term in atom:
        if term in subs:
            result.append(idx_to_sym.get(subs[term], term))
        else:
            result.append(term)
    return result


def or_module(
    goal: Atom,
    depth: int,
    state: ProofState,
    kb: KB,
    embeddings: np.ndarray,
    symbol_index: dict[str, int],
    idx_to_sym: dict[int, str],
    variables: set[str],
) -> list[ProofState]:
    """or_θ^K: attempt every KB rule for goal; collect all resulting proof states (§3.2).

    Returns one ProofState per rule whose head unifies with goal.
    Mirrors Prolog OR (any successful proof suffices → disjunction).
    """
    results: list[ProofState] = []
    for head, body in kb:
        unified = unify(goal, head, state, embeddings, symbol_index, variables)
        if unified is FAIL:
            continue
        sub_results = and_module(body, depth, unified, kb, embeddings, symbol_index,
                                 idx_to_sym, variables)
        results.extend(sub_results)
    return results


def and_module(
    goals: list[Atom],
    depth: int,
    state: ProofState,
    kb: KB,
    embeddings: np.ndarray,
    symbol_index: dict[str, int],
    idx_to_sym: dict[int, str],
    variables: set[str],
) -> list[ProofState]:
    """and_θ^K: prove all subgoals sequentially; require all to succeed (§3.3).

    Mirrors Prolog AND (all body atoms must be proven → conjunction).
    depth=0 returns FAIL (max proof depth exceeded).
    """
    if depth == 0:
        return []
    if not goals:
        return [state]  # empty body → success (line 3 of and pseudocode)
    first, *rest = goals
    first_grounded = apply_substitutions(first, state.substitutions, idx_to_sym)
    sub_states = or_module(first_grounded, depth - 1, state, kb, embeddings,
                           symbol_index, idx_to_sym, variables)
    results: list[ProofState] = []
    for s in sub_states:
        results.extend(and_module(rest, depth, s, kb, embeddings,
                                  symbol_index, idx_to_sym, variables))
    return results


# ── Proof Aggregation ─────────────────────────────────────────────────────────

def prove(
    goal: Atom,
    kb: KB,
    embeddings: np.ndarray,
    symbol_index: dict[str, int],
    idx_to_sym: dict[int, str],
    variables: set[str],
    max_depth: int = 2,
) -> float:
    """Overall proof success score (§3.4): max over all proof paths.

    Aggregates with max because any single successful proof suffices.
    """
    initial = ProofState({}, 1.0)
    proof_states = or_module(goal, max_depth, initial, kb, embeddings,
                              symbol_index, idx_to_sym, variables)
    if not proof_states:
        return 0.0
    return max(s.score for s in proof_states)


# ── Training Objective ────────────────────────────────────────────────────────

def nll_loss(proof_score: float, target: float, eps: float = 1e-9) -> float:
    """Negative log-likelihood loss for a single training atom (§4.1).

    target = 1.0 for known facts, 0.0 for corrupted atoms.
    Corrupted atoms are produced by replacing one argument with a random constant
    (the 'closed-world assumption' negative sampling strategy from §5).
    """
    p = max(min(proof_score, 1.0 - eps), eps)
    if target == 1.0:
        return -math.log(p)
    else:
        return -math.log(1.0 - p)


# ── K-max Gradient Approximation ─────────────────────────────────────────────

def kmax_filter(
    unification_scores: list[tuple[float, int]],   # (score, substitution_index)
    k: int,
) -> list[tuple[float, int]]:
    """K-max heuristic: keep only top-K partial proofs to limit computation (Appendix D).

    Observation: the max aggregation means only proofs near the maximum contribute
    gradients. Discarding low-scoring partial proofs after the first body atom
    approximates the exact gradient while reducing O(n^2) to O(n·K).
    """
    sorted_scores = sorted(unification_scores, key=lambda x: -x[0])
    return sorted_scores[:k]


# ── NTP + ComplEx Joint Training (NTP_λ) ─────────────────────────────────────

def complex_score(
    s_real: np.ndarray, s_imag: np.ndarray,   # predicate embedding (real, imag parts)
    i_real: np.ndarray, i_imag: np.ndarray,   # subject embedding
    j_real: np.ndarray, j_imag: np.ndarray,   # object embedding
) -> float:
    """ComplEx scoring function for link prediction (§4.2, Appendix B).

    ComplEx (Trouillon et al. 2016) represents symbols as complex vectors to capture
    both symmetric and asymmetric relations. NTP_λ shares embeddings with ComplEx
    and uses its loss as an auxiliary signal during early training when NTP proofs
    are still noisy due to random initialisation.
    """
    score = (
        float(np.dot(s_real, i_real * j_real))
        + float(np.dot(s_real, i_imag * j_imag))
        + float(np.dot(s_imag, i_real * j_imag))
        - float(np.dot(s_imag, i_imag * j_real))
    )
    return float(1.0 / (1.0 + math.exp(-score)))   # sigmoid


def joint_loss(
    ntp_loss: float,
    complex_loss: float,
    lambda_aux: float,
) -> float:
    """L_NTP_λ = L_NTP + λ · L_ComplEx (§4.2 Eq. for NTP_λ).

    ComplEx provides gradient signal for embeddings in early training;
    at test time only the NTP is used.
    """
    return ntp_loss + lambda_aux * complex_loss


# ── Rule Induction (Neural ILP) ───────────────────────────────────────────────

class ParameterizedRule:
    """A rule template with latent predicate embeddings to be learned (§3.5).

    Example: θ_r(X, Y) :– θ_s(X, Z), θ_t(Z, Y)
    encodes a transitivity template whose predicates r, s, t are free variables
    optimized by gradient descent to explain observed facts.

    After training, the closest known predicate to each latent embedding is found
    by nearest-neighbour lookup in embedding space (decoding).
    """
    def __init__(self, k: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        limit = math.sqrt(6.0 / (3 * k))
        self.r: np.ndarray = rng.uniform(-limit, limit, size=(k,))  # head predicate
        self.s: np.ndarray = rng.uniform(-limit, limit, size=(k,))  # body pred 1
        self.t: np.ndarray = rng.uniform(-limit, limit, size=(k,))  # body pred 2

    def decode(
        self,
        embeddings: np.ndarray,
        symbol_names: list[str],
        mu: float = math.sqrt(0.5),
    ) -> tuple[str, str, str]:
        """Find closest known predicates via RBF similarity (§3.5).

        Returns (r_name, s_name, t_name) for human-readable rule display.
        """
        def nearest(vec: np.ndarray) -> str:
            scores = [rbf_kernel(vec, embeddings[i], mu) for i in range(len(symbol_names))]
            return symbol_names[int(np.argmax(scores))]
        return nearest(self.r), nearest(self.s), nearest(self.t)

    def confidence(self, embeddings: np.ndarray, symbol_names: list[str],
                   mu: float = math.sqrt(0.5)) -> float:
        """Rule confidence: min RBF similarity to decoded predicates (§3.5).

        Upper bounds the proof score achievable when the induced rule is applied.
        """
        r_name, s_name, t_name = self.decode(embeddings, symbol_names, mu)
        sims = [
            rbf_kernel(self.r, embeddings[symbol_names.index(r_name)], mu),
            rbf_kernel(self.s, embeddings[symbol_names.index(s_name)], mu),
            rbf_kernel(self.t, embeddings[symbol_names.index(t_name)], mu),
        ]
        return min(sims)


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_rbf_kernel_identical_vectors() -> None:
    """Identical vectors should score 1.0 (same symbol unification always succeeds)."""
    v = np.array([0.5, -0.3, 0.8])
    mu = math.sqrt(0.5)
    score = rbf_kernel(v, v, mu)
    assert abs(score - 1.0) < 1e-9


def test_rbf_kernel_orthogonal_vectors() -> None:
    """Orthogonal unit vectors: score < 1 (different symbols do not unify perfectly)."""
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    score = rbf_kernel(a, b, mu=math.sqrt(0.5))
    assert score < 1.0


def test_unify_variable_binds() -> None:
    """Variable in goal should bind to the corresponding constant in head."""
    k = 4
    embeddings = np.eye(5, k)   # 5 symbols, k=4 dims; rows are one-hot-like
    sym_idx = {"grandfatherOf": 0, "ABE": 1, "BART": 2, "s": 3, "i": 4}
    variables = {"Q", "X", "Y", "Z"}

    goal = ["grandfatherOf", "ABE", "BART"]
    head = ["s", "Q", "i"]
    state = ProofState({}, 1.0)

    result = unify(goal, head, state, embeddings, sym_idx, variables)
    assert result is not FAIL
    assert "Q" in result.substitutions                      # Q bound to ABE
    assert result.substitutions["Q"] == sym_idx["ABE"]


def test_unify_arity_mismatch_returns_fail() -> None:
    embeddings = np.eye(3, 2)
    sym_idx = {"a": 0, "b": 1, "c": 2}
    state = ProofState({}, 1.0)
    result = unify(["a", "b"], ["a", "b", "c"], state, embeddings, sym_idx, set())
    assert result is FAIL


def test_prove_fact_directly() -> None:
    """A goal that is itself a fact in the KB should prove with score ~1.0."""
    k = 4
    embeddings = np.eye(6, k)
    sym_idx = {"fatherOf": 0, "ABE": 1, "HOMER": 2, "parentOf": 3, "BART": 4, "X": 5}
    idx_to_sym = {v: k for k, v in sym_idx.items()}
    variables: set[str] = set()  # no variables in this test

    kb: KB = [
        (["fatherOf", "ABE", "HOMER"], []),   # fact
    ]
    goal = ["fatherOf", "ABE", "HOMER"]
    score = prove(goal, kb, embeddings, sym_idx, idx_to_sym, variables, max_depth=1)
    assert score > 0.99


def test_nll_loss_known_fact() -> None:
    """Perfect proof score for a known fact should yield near-zero loss."""
    loss = nll_loss(proof_score=0.999, target=1.0)
    assert loss < 0.01


def test_nll_loss_corrupted_atom() -> None:
    """Zero proof score for a corrupted atom should yield near-zero loss."""
    loss = nll_loss(proof_score=0.001, target=0.0)
    assert loss < 0.01


def test_kmax_filter() -> None:
    """K-max keeps top-K scoring partial proofs."""
    scores = [(0.9, 0), (0.3, 1), (0.7, 2), (0.1, 3)]
    top2 = kmax_filter(scores, k=2)
    assert len(top2) == 2
    assert top2[0][0] == 0.9


def test_parameterized_rule_decode() -> None:
    """Parameterized rule should decode to nearest predicate by name."""
    k = 4
    embeddings = np.eye(3, k)
    symbol_names = ["fatherOf", "parentOf", "grandpaOf"]
    rule = ParameterizedRule(k, seed=42)
    # Point rule.r directly at embedding of "fatherOf"
    rule.r = embeddings[0].copy()
    rule.s = embeddings[1].copy()
    rule.t = embeddings[2].copy()
    r, s, t = rule.decode(embeddings, symbol_names)
    assert r == "fatherOf"
    assert s == "parentOf"
    assert t == "grandpaOf"


def test_complex_score_range() -> None:
    """ComplEx score should be in (0, 1) for sigmoid output."""
    rng = np.random.default_rng(0)
    k = 8
    s_r, s_i = rng.standard_normal(k), rng.standard_normal(k)
    i_r, i_i = rng.standard_normal(k), rng.standard_normal(k)
    j_r, j_i = rng.standard_normal(k), rng.standard_normal(k)
    score = complex_score(s_r, s_i, i_r, i_i, j_r, j_i)
    assert 0.0 < score < 1.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: batch proving (Appendix C) — requires GPU-parallel matrix unification; numpy single-threaded only
# uncovered: Countries/Kinship/Nations/UMLS benchmark evaluation — requires actual KB data files
# uncovered: gradient descent training loop — requires autograd framework (not stdlib/numpy)
# uncovered: exact cycle detection via tortoise-and-hare — simplified to single-application check here
