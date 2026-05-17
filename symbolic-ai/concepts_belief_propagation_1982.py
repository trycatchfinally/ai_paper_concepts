"""
Pearl (1982) — "Reverend Bayes on Inference Engines: A Distributed Hierarchical Approach"
AAAI-82 Proceedings, pp. 133-136.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ── Inference Net Structure ────────────────────────────────────────────────────

# An inference net is a directed acyclic tree where each node is a multi-valued
# variable (a finite partition of possible states). Arcs encode "if Ai then Bi"
# rules quantified by a conditional probability matrix. (§ Definitions)

@dataclass
class Node:
    name:    str
    n_states: int                          # number of states (hypotheses) this variable can take

    # Each node stores two belief parameter vectors (§ Propagation):
    lam:  np.ndarray = field(default_factory=lambda: np.array([]))  # paper: λ  — evidential support from diagnostic descendants
    pi:   np.ndarray = field(default_factory=lambda: np.array([]))  # paper: π  — anticipatory support from ancestors

    # Conditional probability matrix M(B|A): M_ij = P(Bj | Ai)
    # Rows index parent states; cols index this node's states.
    cpt:  Optional[np.ndarray] = None     # paper: Λ(B|A); "arc-matrix" connecting parent A to child B

    parent:   Optional[Node]   = None
    children: list[Node]       = field(default_factory=list)

    # Last λ-message this node sent upward (used for decoupling; see Equation 10)
    last_lam_msg: np.ndarray   = field(default_factory=lambda: np.array([]))

    def __post_init__(self) -> None:
        if self.lam.size == 0:
            self.lam = np.ones(self.n_states)   # anticipatory prior: uniform
        if self.pi.size == 0:
            self.pi  = np.ones(self.n_states)


# ── Conditional Independence Assumption ───────────────────────────────────────

# The structural assumption that each node communicates only with its immediate
# parent and children implies the "weak" conditional independence:
#
#   P(Bj, Ck | Ai) = P(Bj | Ai) * P(Ck | Ai)     (Equation 4)
#
# Pearl distinguishes this from the "over-restrictive" form used by Pednault et al.
# [8], which also asserted independence with respect to the complements ~Ai.
# The weak form is sufficient for correct Bayes inference in multi-valued variables.

def check_conditional_independence(
    p_b_given_a: np.ndarray,   # shape (n_a, n_b)
    p_c_given_a: np.ndarray,   # shape (n_a, n_c)
    p_bc_given_a: np.ndarray,  # shape (n_a, n_b, n_c)
    tol: float = 1e-9,
) -> bool:
    """Verify weak conditional independence: P(Bj,Ck|Ai) = P(Bj|Ai)*P(Ck|Ai)."""
    n_a, n_b = p_b_given_a.shape
    n_c      = p_c_given_a.shape[1]
    expected = np.einsum("ij,ik->ijk", p_b_given_a, p_c_given_a)  # outer product per parent state
    return bool(np.allclose(p_bc_given_a, expected, atol=tol))


# ── Product Rule: Combining Top and Bottom Evidence ────────────────────────────

# For any node B, the data splits into D↑(B) (above B) and D↓(B) (below B).
# The single-link separating D↑ from D↓ lets Bayes theorem factor as:
#
#   P(Bi | D↑(B), D↓(B))  ∝  P(D↓(B) | Bi) * P(Bi | D↑(B))
#                          =  λ(Bi) * π(Bi)       (Equation 7 / "product rule")

def belief(lam: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Compute posterior belief vector P(B) = α * λ(B) * π(B)  (Equation 7)."""
    raw: np.ndarray = lam * pi
    total: float    = float(raw.sum())
    if total == 0.0:
        return np.full_like(raw, 1.0 / len(raw))
    return np.array(raw / total)   # α is the normalization constant


# ── Message Computation ────────────────────────────────────────────────────────

# Two messages flow between each node and its parent (§ Propagation, step 1):
#
#  ρ  (rho, sent DOWNWARD to children): the current probability distribution
#     P(B); identical to belief(λ, π).
#
#  r  (sent UPWARD to parent): the diagnostic contribution of D↓(B) to the
#     parent A's states.  r = M^T · λ   where M is the CPT for the B→A link.
#     Equation 8: r = M * α * λ   (matrix-vector product, M transposed here)

def compute_rho(node: Node) -> np.ndarray:
    """ρ message sent downward to each child: current belief of node. (step 1)"""
    return belief(node.lam, node.pi)


def compute_r(node: Node) -> np.ndarray:
    """r message sent upward to parent: diagnostic support for parent's states.
    r_j = Σ_i  P(Bi | Aj) * λ(Bi)   — Equation 8 transposed.
    Dimensionality of r equals the number of parent states."""
    assert node.cpt is not None, "CPT required to send message to parent"
    # cpt shape: (n_parent_states, n_self_states)  → r shape: (n_parent_states,)
    return np.array(node.cpt @ node.lam)   # Equation 8: r = M * α * λ  (unnormalized)


# ── Updating Rules ─────────────────────────────────────────────────────────────

# When node B is activated (step 2), it reads the ρ message from its parent A
# and the r messages (η₁, η₂, …) from each child, then revises λ and π.

def update_lam(node: Node) -> None:
    """Bottom-up update: λ(Bi) = Π_{children C} η_C(Bi)  (step 3 / Equation 9).
    λ is the term-by-term product of all child r-messages received by this node."""
    if not node.children:
        return  # leaf node; λ set by boundary condition
    lam_new = np.ones(node.n_states)
    for child in node.children:
        r_from_child = compute_r(child)
        # r_from_child has length n_self (this node's state count, = parent of child)
        lam_new *= r_from_child
    node.lam = lam_new


def update_pi(node: Node, rho_from_parent: np.ndarray) -> None:
    """Top-down update: π(Bi) computed from parent's ρ and the CPT.
    π(Bi) = β * Σ_j P(Bi|Aj) * P(Aj) / (r'_j)   (step 4 / Equation 10).
    Division by last_lam_msg removes B's own prior λ-contribution from P(A),
    decoupling top and bottom evidences to prevent infinite update loops."""
    assert node.cpt is not None
    parent_prob = rho_from_parent                              # P(A) from parent
    # Remove B's stale λ contribution from parent belief  (Equation 10 denominator)
    if node.last_lam_msg.size > 0 and np.all(node.last_lam_msg != 0):
        corrected_parent = parent_prob / node.last_lam_msg    # element-wise
    else:
        corrected_parent = parent_prob
    # π(Bi) = Σ_j P(Bi | Aj) * corrected_parent_j
    node.pi = np.array(node.cpt.T @ corrected_parent)         # shape: (n_self,)


# ── Boundary Conditions ────────────────────────────────────────────────────────

# Two special cases for terminal nodes (§ Top and Bottom node):

def set_leaf_anticipatory(node: Node) -> None:
    """Anticipatory leaf: variable not yet observed.
    λ(Bi) = (1, 1, …, 1) — contributes no diagnostic information. (§ boundary)"""
    node.lam = np.ones(node.n_states)


def set_leaf_observed(node: Node, observed_state: int) -> None:
    """Data-node leaf: variable observed in state j.
    λ(Bi) = δ_{i,j} — a one-hot vector. (§ boundary, Equation 5)"""
    node.lam = np.zeros(node.n_states)
    node.lam[observed_state] = 1.0


def set_root_prior(node: Node, prior: np.ndarray) -> None:
    """Root node: no parent above it; π(Bi) = prior probability P(Bi).
    This is the only node requiring a subjective prior assessment. (§ boundary)"""
    node.pi = prior.copy()


# ── Odds-Ratio / Binary-Variable Form ─────────────────────────────────────────

# The celebrated binary Bayes formula (shown as motivation in the paper):
#   O(H | E) = λ(E) * O(H)
# where λ(E) = P(E|H) / P(E|¬H) is the likelihood ratio and O(H) = P(H)/P(¬H).
# This is the special case of the product rule for n=2 states. (§ Combining Evidences)

def binary_posterior_odds(
    prior_odds: float,           # O(H) = P(H) / P(¬H)
    likelihood_ratio: float,     # λ(E) = P(E|H) / P(E|¬H)
) -> float:
    """O(H|E) = λ(E) * O(H)  — binary Bayes update in odds form."""
    return likelihood_ratio * prior_odds


# ── Complexity Properties ──────────────────────────────────────────────────────

# For an m-ary tree with n states per node (§ Properties of the Updating Scheme):
#   Storage per processor:   n² + mn + 2n  real numbers
#   Multiplications per update: 2n² + mn + 2n
# Both are O(n²) — proportional to the number of rules each variable invokes.
# Convergence: in parallel execution, diffusion completes in O(diameter) steps.

def storage_per_node(n_states: int, n_children: int) -> int:
    """n² + m*n + 2n  where m = number of children, n = states per node. (§ Properties)"""
    n, m = n_states, n_children
    return n * n + m * n + 2 * n


def mults_per_update(n_states: int, n_children: int) -> int:
    """2n² + m*n + 2n  multiplications per update cycle. (§ Properties)"""
    n, m = n_states, n_children
    return 2 * n * n + m * n + 2 * n


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_product_rule() -> None:
    """Illustrates the core product rule: belief = α * λ * π (Equation 7)."""
    lam = np.array([0.8, 0.2])    # evidential support from descendants
    pi  = np.array([0.6, 0.4])    # anticipatory support from ancestors
    b   = belief(lam, pi)
    # Expected: proportional to [0.48, 0.08] → [0.857, 0.143]
    assert abs(b.sum() - 1.0) < 1e-9
    assert b[0] > b[1]


def test_example_binary_odds() -> None:
    """Illustrates Bayes likelihood-ratio updating for binary hypothesis. (§ Combining)"""
    prior_odds = 0.25                  # O(H) = P(H=0.2)/P(¬H=0.8)
    lam_e      = 4.0                  # likelihood ratio strongly favours H
    posterior  = binary_posterior_odds(prior_odds, lam_e)
    assert abs(posterior - 1.0) < 1e-9  # posterior odds = 1.0  → P(H|E) = 0.5


def test_example_r_message_upward() -> None:
    """Illustrates r message: diagnostic contribution of subtree to parent. (Eq. 8)"""
    # Parent A has 2 states; child B has 3 states.
    cpt = np.array([              # P(Bj | Ai)  — shape (n_parent=2, n_child=3)
        [0.7, 0.2, 0.1],
        [0.1, 0.3, 0.6],
    ])
    child = Node(name="B", n_states=3, cpt=cpt)
    child.lam = np.array([1.0, 0.0, 0.0])   # B observed in state 0 (one-hot)
    r = compute_r(child)
    # r_j = Σ_i  cpt[j,i] * lam[i]  — shape (n_parent,)
    assert r.shape == (2,)
    assert abs(r[0] - 0.7) < 1e-9   # P(B0|A0)*1 = 0.7
    assert abs(r[1] - 0.1) < 1e-9   # P(B0|A1)*1 = 0.1


def test_example_leaf_boundary() -> None:
    """Illustrates boundary conditions: anticipatory vs. data-node leaf. (§ boundary)"""
    anticipatory = Node(name="E1", n_states=2)
    set_leaf_anticipatory(anticipatory)
    assert np.all(anticipatory.lam == 1.0)   # no diagnostic info

    observed = Node(name="E2", n_states=3)
    set_leaf_observed(observed, observed_state=1)
    assert observed.lam[1] == 1.0
    assert observed.lam[0] == 0.0 and observed.lam[2] == 0.0


def test_example_conditional_independence() -> None:
    """Verifies weak conditional independence check for a small case. (Equation 4)"""
    n_a, n_b, n_c = 2, 2, 2
    p_b_a = np.array([[0.7, 0.3], [0.4, 0.6]])   # P(Bj|Ai)
    p_c_a = np.array([[0.9, 0.1], [0.5, 0.5]])   # P(Ck|Ai)
    # Construct joint that exactly satisfies weak CI
    p_bc_a = np.einsum("ij,ik->ijk", p_b_a, p_c_a)
    assert check_conditional_independence(p_b_a, p_c_a, p_bc_a)


def test_example_storage_complexity() -> None:
    """Verifies storage formula for a node in a binary tree with n=5 states. (§ Properties)"""
    n, m = 5, 2         # 5-state variable, 2 children
    s = storage_per_node(n, m)
    assert s == 5*5 + 2*5 + 2*5   # == 45


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full asynchronous simulation loop — the token-passing game (§ Illustration,
#   Figure 2) involves six sequential stages; simulating it adds runtime complexity
#   without clarifying the core mathematical contribution beyond the update rules above.
# uncovered: extension to DAGs with multiple parents — Pearl mentions the power-set
#   generalization briefly; it requires exponential CPT size and was not the paper's focus.
# uncovered: inductive correctness proof for λ and π — the bottom-up/top-down induction
#   (§ Summary of Proofs) is a mathematical argument; code would not add insight over
#   the equations.
# uncovered: HEARSAY-style blackboard architecture — the distributed asynchronous control
#   model (reference [4]) is an architectural analogy, not a mathematical contribution of
#   this paper.
