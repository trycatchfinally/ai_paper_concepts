"""
Xu et al. (2018) — "A Semantic Loss Function for Deep Learning with Symbolic Knowledge"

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

# ── Semantic Loss: Definition ─────────────────────────────────────────────────

# Definition 1 (§3.1): semantic loss between sentence α and probability vector p.
#
#   L_s(α, p) = -log P(α | p)
#
# where P(α | p) = sum over worlds x satisfying α of prod_i p_i^x_i (1-p_i)^(1-x_i)
# This is the negative log of the probability of sampling a satisfying state
# when each variable X_i is drawn independently with probability p_i.
#
# Key semantic properties (§3.2):
#   Monotonicity  (Axiom 1): α ⊨ β  ⟹  L_s(α, p) ≥ L_s(β, p)
#   Semantic Equiv (Prop 2): α ≡ β  ⟹  L_s(α, p) = L_s(β, p)   (syntax-independent)
#   Identity      (Axiom 2): L_s(x, x) = 0   for any state x
#   Satisfaction  (Prop 3):  x ⊨ α   ⟹  L_s(α, x) = 0


def satisfying_states(n_vars: int, satisfies: Callable[[list[int]], bool]) -> list[list[int]]:
    """Enumerate all 2^n states and return those satisfying the constraint.

    Used to compute semantic loss by Definition 1 exactly (exponential; only
    practical for small n as in the paper's examples with n ≤ 4).
    """
    states: list[list[int]] = []
    for mask in range(1 << n_vars):
        state = [(mask >> i) & 1 for i in range(n_vars)]
        if satisfies(state):
            states.append(state)
    return states


def semantic_loss(
    p: list[float],
    satisfies: Callable[[list[int]], bool],
    eps: float = 1e-15,
) -> float:
    """Semantic loss L_s(α, p) by Definition 1.

    Computes the negative log of the probability of sampling a satisfying state.
    Exponential in n_vars — only practical for small toy examples.
    """
    n = len(p)
    prob_satisfy = 0.0
    for mask in range(1 << n):
        state = [(mask >> i) & 1 for i in range(n)]
        if satisfies(state):
            # probability of sampling this state under independent Bernoulli p
            prob = 1.0
            for i, xi in enumerate(state):
                prob *= p[i] if xi == 1 else (1.0 - p[i])
            prob_satisfy += prob
    return -math.log(max(prob_satisfy, eps))


# ── One-Hot Constraint ─────────────────────────────────────────────────────────

def one_hot_satisfies(state: list[int]) -> bool:
    """Exactly-one constraint: exactly one indicator must be true (§2, §4).

    Used in multi-class classification: the network output p encodes a
    categorical distribution, and semantic loss penalises ambiguous outputs
    even on unlabeled data (semi-supervised learning signal).
    """
    return sum(state) == 1


def semantic_loss_one_hot(p: list[float]) -> float:
    """Closed-form semantic loss for the exactly-one constraint (§4.1).

    Derived analytically from Definition 1:
      L_s = -log( sum_i p_i * prod_{j≠i} (1 - p_j) )
    Computable in O(n^2) time — directly enumerates the n satisfying branches.
    """
    prob = 0.0
    for i, pi in enumerate(p):
        # Branch where X_i = 1 and all others = 0
        branch = pi
        for j, pj in enumerate(p):
            if j != i:
                branch *= (1.0 - pj)
        prob += branch
    return -math.log(max(prob, 1e-15))


def semantic_loss_one_hot_via_definition(p: list[float]) -> float:
    """Verify closed-form by comparing to Definition 1 enumeration."""
    return semantic_loss(p, one_hot_satisfies)


# ── Axiomatic Properties ──────────────────────────────────────────────────────

def verify_monotonicity(
    p: list[float],
    satisfies_alpha: Callable[[list[int]], bool],
    satisfies_beta: Callable[[list[int]], bool],
) -> bool:
    """Axiom 1 (§3.2): if α ⊨ β then L_s(α, p) ≥ L_s(β, p).

    α ⊨ β means every state satisfying α also satisfies β.
    More restrictive constraint (α) ⟹ higher semantic loss.
    """
    # Check α ⊨ β: every α-state is a β-state
    n = len(p)
    for mask in range(1 << n):
        state = [(mask >> i) & 1 for i in range(n)]
        if satisfies_alpha(state) and not satisfies_beta(state):
            return False  # α does not entail β; test precondition violated
    loss_alpha = semantic_loss(p, satisfies_alpha)
    loss_beta = semantic_loss(p, satisfies_beta)
    return loss_alpha >= loss_beta - 1e-9


def verify_satisfaction(
    state: list[int],
    satisfies: Callable[[list[int]], bool],
) -> bool:
    """Proposition 3 (§3.2): if x ⊨ α then L_s(α, x) = 0.

    When p is a deterministic vector (all 0 or 1) matching a satisfying state,
    semantic loss is exactly zero.
    """
    if not satisfies(state):
        return True  # precondition not met; nothing to verify
    p = [float(x) for x in state]
    loss = semantic_loss(p, satisfies)
    return abs(loss) < 1e-9


# ── Arithmetic Circuit for Tractable WMC ──────────────────────────────────────

class ArithmeticCircuit:
    """AND/OR arithmetic circuit representing L_s via weighted model counting (§5.1).

    The semantic loss computation is a weighted model count (WMC) task.
    A Boolean circuit is compiled into an arithmetic circuit by replacing:
      AND gates  →  multiplication
      OR  gates  →  addition
    Then a single bottom-up pass evaluates P(α | p), and a top-down pass
    computes partial derivatives for backpropagation (Darwiche & Marquis 2002).

    This toy implementation encodes the exactly-one circuit for n=3 (Figure 3-4).
    """

    def evaluate_one_hot_3(self, p: list[float]) -> float:
        """Evaluate the exactly-one-of-3 circuit: (x1 ∧ ¬x2 ∧ ¬x3) ∨ (¬x1 ∧ x2 ∧ ¬x3) ∨ (¬x1 ∧ ¬x2 ∧ x3).

        Circuit form from Figure 4 of the paper. The result equals P(α | p).
        """
        assert len(p) == 3
        # Three AND-branches, each selecting exactly one variable as true
        branch0 = p[0] * (1 - p[1]) * (1 - p[2])   # x1 ∧ ¬x2 ∧ ¬x3
        branch1 = (1 - p[0]) * p[1] * (1 - p[2])   # ¬x1 ∧ x2 ∧ ¬x3
        branch2 = (1 - p[0]) * (1 - p[1]) * p[2]   # ¬x1 ∧ ¬x2 ∧ x3
        prob = branch0 + branch1 + branch2            # OR: sum (deterministic decomposition)
        return float(prob)

    def gradient_one_hot_3(self, p: list[float]) -> list[float]:
        """∂L_s/∂p_i for the exactly-one-of-3 circuit (top-down pass).

        Returns gradient vector for use in backpropagation.
        """
        prob = self.evaluate_one_hot_3(p)
        grad = [0.0] * 3
        for i in range(3):
            # Partial derivative of P(α | p) w.r.t. p[i]
            # = P(α | p) evaluated with x_i fixed to 1 minus with x_i fixed to 0,
            # both renormalized — efficiently computed as:
            p1 = list(p); p1[i] = 1.0
            p0 = list(p); p0[i] = 0.0
            dp = self.evaluate_one_hot_3(p1) - self.evaluate_one_hot_3(p0)
            # Chain rule: d(-log P) / dp_i = -dp / P
            grad[i] = -dp / max(prob, 1e-15)
        return grad


# ── Semi-supervised Loss ───────────────────────────────────────────────────────

def combined_loss(
    supervised_loss: float,
    p_unlabeled: list[float],
    w: float = 0.005,              # semantic loss weight tuned on validation set (§4.2)
) -> float:
    """Total loss = CE on labeled + w · L_s on unlabeled (§4.1 Eq.).

    Semantic loss on unlabeled data forces the network to make confident
    one-hot predictions even without a ground-truth label.  This is the
    semi-supervised learning signal described in §4.
    """
    sl = semantic_loss_one_hot(p_unlabeled)
    return supervised_loss + w * sl


# ── Structured Output: Path and Ordering Constraints ──────────────────────────

def valid_path_satisfies(
    n_nodes: int,
    edges: list[tuple[int, int]],
    source: int,
    dest: int,
) -> Callable[[list[int]], bool]:
    """Return a satisfies function for the valid simple path constraint (§5.2, Table 4).

    state[i] = 1 means edge i is included in the path.
    The constraint requires selected edges to form a simple path from source to dest.
    """
    def _sat(state: list[int]) -> bool:
        # Build adjacency from selected edges
        adj: dict[int, list[int]] = {i: [] for i in range(n_nodes)}
        selected = [edges[i] for i, s in enumerate(state) if s == 1]
        for u, v in selected:
            adj[u].append(v)
            adj[v].append(u)
        # Degree constraints: source and dest have degree 1, others 0 or 2
        for node in range(n_nodes):
            deg = len(adj[node])
            if node in (source, dest):
                if deg != 1:
                    return False
            else:
                if deg not in (0, 2):
                    return False
        # Connectivity: source should reach dest
        if not selected:
            return False
        visited: set[int] = set()
        stack = [source]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adj[cur])
        return dest in visited
    return _sat


def ordering_satisfies(n: int) -> Callable[[list[int]], bool]:
    """Return satisfies function for total ordering of n items (§5.2, Table 5).

    state encodes an n×n indicator matrix X_{ij} where X_{ij}=1 means item i
    is placed at position j.  Valid ordering = permutation matrix.
    """
    def _sat(state: list[int]) -> bool:
        # state has n*n bits; reshape to n×n matrix
        assert len(state) == n * n
        mat = [state[i * n:(i + 1) * n] for i in range(n)]
        # Each row must sum to 1 (item at exactly one position)
        for row in mat:
            if sum(row) != 1:
                return False
        # Each column must sum to 1 (each position holds exactly one item)
        for j in range(n):
            if sum(mat[i][j] for i in range(n)) != 1:
                return False
        return True
    return _sat


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_semantic_loss_one_hot_perfect_output() -> None:
    """Prop 3: deterministic one-hot vector satisfying constraint → loss = 0."""
    p = [1.0, 0.0, 0.0]
    loss = semantic_loss_one_hot(p)
    assert abs(loss) < 1e-9


def test_semantic_loss_one_hot_uniform_output() -> None:
    """Uniform output should incur positive semantic loss (constraint rarely satisfied)."""
    p = [1 / 3, 1 / 3, 1 / 3]
    loss = semantic_loss_one_hot(p)
    assert loss > 0.0


def test_semantic_loss_matches_definition() -> None:
    """Closed-form one-hot loss must match brute-force Definition 1."""
    p = [0.6, 0.3, 0.1]
    cf = semantic_loss_one_hot(p)
    defn = semantic_loss_one_hot_via_definition(p)
    assert abs(cf - defn) < 1e-9


def test_monotonicity_one_hot_vs_at_least_one() -> None:
    """Axiom 1: exactly-one ⊨ at-least-one ⟹ L_s(exactly-one) ≥ L_s(at-least-one)."""
    p = [0.4, 0.4, 0.2]

    def at_least_one(state: list[int]) -> bool:
        return sum(state) >= 1

    ok = verify_monotonicity(p, one_hot_satisfies, at_least_one)
    assert ok


def test_satisfaction_zero_loss() -> None:
    """Prop 3: one-hot state that satisfies constraint gives zero loss."""
    state = [1, 0, 0]
    assert verify_satisfaction(state, one_hot_satisfies)


def test_semantic_loss_label_literal() -> None:
    """Axiom 3 (Label-Literal Correspondence): L_s(X, p) ∝ -log(p) for single variable."""
    # For a single variable X with constraint 'X must be 1': L_s = -log(p)
    for p_val in [0.1, 0.5, 0.9]:
        expected = -math.log(p_val)
        actual = semantic_loss([p_val], lambda s: s[0] == 1)
        assert abs(actual - expected) < 1e-9


def test_arithmetic_circuit_matches_semantic_loss() -> None:
    """Arithmetic circuit P(α | p) must match brute-force probability."""
    p = [0.5, 0.3, 0.2]
    circuit = ArithmeticCircuit()
    prob_circuit = circuit.evaluate_one_hot_3(p)
    # Compute reference by enumeration
    prob_enum = 0.0
    for mask in range(8):
        state = [(mask >> i) & 1 for i in range(3)]
        if one_hot_satisfies(state):
            prob_val = 1.0
            for i, xi in enumerate(state):
                prob_val *= p[i] if xi else (1.0 - p[i])
            prob_enum += prob_val
    assert abs(prob_circuit - prob_enum) < 1e-9


def test_ordering_satisfies_valid_permutation() -> None:
    """Valid permutation matrix should satisfy ordering constraint."""
    sat = ordering_satisfies(2)
    # [[1,0],[0,1]] encodes item 0 → pos 0, item 1 → pos 1
    assert sat([1, 0, 0, 1])
    # [[1,1],[0,0]] is invalid (not a permutation)
    assert not sat([1, 1, 0, 0])


def test_combined_loss_decreases_with_confidence() -> None:
    """Combined loss should decrease as prediction becomes more confident."""
    w = 0.005
    uncertain = combined_loss(0.5, [0.33, 0.33, 0.34], w)
    confident = combined_loss(0.5, [0.99, 0.005, 0.005], w)
    assert confident < uncertain


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SDD knowledge compilation — requires external SDD/d-DNNF compiler (Darwiche 2011)
# uncovered: grid shortest path constraint compilation — requires Nishino et al. (2017) ZDD encoder
# uncovered: semi-supervised MNIST/FASHION/CIFAR-10 experiments — require deep learning framework
# uncovered: fuzzy PSL baseline encoding — included in Appendix E but excluded as non-core
