"""
Pearl (1982) — "Reverend Bayes on Inference Engines: A Distributed Hierarchical Approach"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Inference net structure ────────────────────────────────────────────────────
# Paper §"Definitions and Nomenclature": an inference net is a directed acyclic
# tree (singly connected) where each node is a variable with k discrete states.
# A branch A → B with matrix M(B|A) represents rules "if Aᵢ then Bⱼ".
# M(B|A)ᵢⱼ = P(Bⱼ|Aᵢ) — paper's conditional probability matrix.
# Leaf nodes are observable; internal nodes are hypotheses.

@dataclass
class InferenceNode:
    """
    One node (variable) in Pearl's inference net.
    Paper: each node manages its own belief parameters λ(Bᵢ) and π(Bᵢ).
    """
    name:    str
    n_states: int                              # number of discrete states
    lambda_: np.ndarray = field(default_factory=lambda: np.ones(1))   # λ vector; evidence from below
    pi:       np.ndarray = field(default_factory=lambda: np.ones(1))   # π vector; support from above
    parent:   Optional["InferenceNode"] = None
    children: list["InferenceNode"]     = field(default_factory=list)

    # link matrices from parent to this node: M(self|parent)
    # M_ij = P(state_j of self | state_i of parent)
    parent_link: Optional[np.ndarray] = None   # n_parent_states × n_states matrix


# ── Belief parameters ─────────────────────────────────────────────────────────
# Paper eq. (5) and (6): each node B maintains two parameter vectors:
#   λ(Bᵢ) = P(D^d(B) | Bᵢ)   — evidential support from diagnostic descendants
#   π(Bᵢ) = P(Bᵢ | D^u(B))   — anticipatory support from ancestors
# where D^d(B) = data from sub-tree rooted at B,
#       D^u(B) = data from the network above B.
# Total belief: P(Bᵢ) = α λ(Bᵢ) π(Bᵢ)   (paper eq. 7)

def compute_belief(lambda_: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """
    P(Bᵢ | all evidence) ∝ λ(Bᵢ) · π(Bᵢ).
    Normalisation constant α chosen so beliefs sum to 1 (paper eq. 7).
    """
    belief: np.ndarray = lambda_ * pi
    total = float(belief.sum())
    if total == 0.0:
        result: np.ndarray = np.ones_like(belief) / len(belief)
        return result
    norm: np.ndarray = belief / total
    return norm


# ── Message passing ────────────────────────────────────────────────────────────
# Paper §"Propagation of Information Through the Network":
# Each processor (node) computes two messages:
#   ρ (rho): the current P(Bᵢ) vector — sent to every child (top-down)
#   τ (tau): diagnostic contribution to father — sent to parent (bottom-up)
#              τ = M' λ  (eq. 8), where M is the link matrix to the father.
# The parent uses τ messages from all children to update its own λ.
# The parent broadcasts its ρ message; children use it to update their π.

def compute_tau(lambda_: np.ndarray, M_child_to_parent: np.ndarray) -> np.ndarray:
    """
    Bottom-up message τ from child to parent (paper eq. 8).
    τ = M(A|child)' · λ(child)
    Dimensionality: n_parent_states; each component is the diagnostic contribution
    to belief in one parent state.
    """
    result: np.ndarray = M_child_to_parent.T @ lambda_    # eq. 8: r = M' λ
    return result


def update_lambda_from_children(
    child_lambdas: list[np.ndarray],
    child_to_parent_matrices: list[np.ndarray],
) -> np.ndarray:
    """
    Bottom-up update: λ(Bᵢ) = Π_k τ_k(Bᵢ)  (paper eq. 9).
    Each child contributes a factor τ_k via its link matrix to B.
    The product is term-by-term (element-wise) over all children.
    """
    result = np.ones(child_to_parent_matrices[0].shape[1])   # initialise to 1
    for lam, M in zip(child_lambdas, child_to_parent_matrices):
        tau = compute_tau(lam, M)
        result = result * tau    # element-wise product (eq. 9)
    return result


def update_pi_from_parent(
    parent_belief: np.ndarray,      # P(Aj) — current belief of parent node
    tau_from_self: np.ndarray,      # τ' that was previously sent by *this* child to parent
    M_self_to_parent: np.ndarray,   # link matrix P(parent states | self states); n_parent × n_self
) -> np.ndarray:
    """
    Top-down update: π(Bᵢ) = β Σ_j P(Bᵢ|Aⱼ) P(Aⱼ) / τ'ⱼ  (paper eq. 10).
    Division by τ' removes B's own diagnostic contribution from parent's belief
    to avoid double-counting (the key trick for single-pass propagation).
    P(Aⱼ) is the parent's current belief; τ'ⱼ is the last message from B to A.
    """
    # parent_corrected[j] = P(Aj) / tau_from_self[j]  — deducted contribution of self
    safe_tau = np.where(tau_from_self == 0.0, 1e-300, tau_from_self)
    parent_corrected = parent_belief / safe_tau
    pi_vec: np.ndarray = M_self_to_parent.T @ parent_corrected   # sum over parent states Aⱼ
    total = float(pi_vec.sum())
    if total == 0.0:
        even: np.ndarray = np.ones_like(pi_vec) / len(pi_vec)
        return even
    normed: np.ndarray = pi_vec / total
    return normed


# ── Boundary conditions ────────────────────────────────────────────────────────
# Paper §"The terminal nodes in the tree require special boundary conditions":
#   Anticipatory node (unobserved leaf): λ(Bᵢ) = 1 for all i.
#   Data node (observed leaf, state j observed): λ = (0,...,0,1,0,...,0) with 1 at j.
# Root node: π is set to the prior P(root).

def leaf_lambda_unobserved(n_states: int) -> np.ndarray:
    """Anticipatory node: no diagnostic information from below → λ = (1,...,1)."""
    return np.ones(n_states)


def leaf_lambda_observed(n_states: int, observed_state: int) -> np.ndarray:
    """Data node: certain observation of state j → λ is indicator vector."""
    lam = np.zeros(n_states)
    lam[observed_state] = 1.0
    return lam


# ── Single-pass convergence guarantee ────────────────────────────────────────
# Paper §"Properties of the Updating Scheme":
# 1. Each observation diffuses through the tree in a single pass (time = diameter).
# 2. Infinite relaxation loops are eliminated by the (λ, π) separation:
#    λ is only modified by bottom-up messages; π only by top-down messages.
#    This decoupling prevents the self-reinforcement loop.
# 3. The scheme is efficient: O(n² + mn + 2n) operations per node update.

@dataclass
class PropagationStats:
    """
    Tracks propagation statistics for a tree with m children per node and n states.
    Storage and operation counts per node (paper §"Properties"):
    """
    n_states:          int     # n: number of states per node
    n_children:        int     # m: number of children per node
    storage_per_node:  int = 0
    ops_per_update:    int = 0

    def __post_init__(self) -> None:
        n, m = self.n_states, self.n_children
        self.storage_per_node = n * n + m * n + 2 * n    # n²+mn+2n (paper §Properties)
        self.ops_per_update   = 2 * n * n + m * n + 2 * n  # 2n²+mn+2n multiplications


# ── Token game illustration ────────────────────────────────────────────────────
# Paper §"A Token Game Illustration": propagation visualised as tokens moving
# along edges.  White tokens travel upward (bottom-up diagnostic evidence);
# black tokens travel downward (top-down anticipatory updates).
# After at most diameter(tree) rounds, all tokens are absorbed and the net
# reaches a new equilibrium with correct posteriors everywhere.

@dataclass
class TokenState:
    """Simplified representation of a token in the propagation game."""
    direction: str    # "up" (white, diagnostic) or "down" (black, anticipatory)
    source:    str    # name of sending node
    target:    str    # name of receiving node


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_binary_tree_propagation() -> None:
    # Two-level binary tree: root A with children B, C; C observes state 0.
    n = 2   # binary variables
    # Set up leaf B as unobserved, leaf C as observing state 0
    lambda_B = leaf_lambda_unobserved(n)
    lambda_C = leaf_lambda_observed(n, observed_state=0)
    # Conditional probability matrix P(A|B), P(A|C)
    M_B_to_A = np.array([[0.7, 0.3], [0.4, 0.6]])   # P(B states | A states)
    M_C_to_A = np.array([[0.8, 0.2], [0.3, 0.7]])
    # Bottom-up: compute λ(A) from children
    lambda_A = update_lambda_from_children([lambda_B, lambda_C], [M_B_to_A, M_C_to_A])
    # Root prior π(A) = [0.5, 0.5]
    pi_A = np.array([0.5, 0.5])
    belief_A = compute_belief(lambda_A, pi_A)
    assert abs(belief_A.sum() - 1.0) < 1e-9


def test_example_tau_message() -> None:
    # τ from a binary child with λ = [0.8, 0.2] through link matrix
    lambda_child = np.array([0.8, 0.2])
    M = np.array([[0.7, 0.3], [0.4, 0.6]])   # 2×2
    tau = compute_tau(lambda_child, M)
    # τ = M' λ = [0.7*0.8 + 0.4*0.2, 0.3*0.8 + 0.6*0.2]
    expected = M.T @ lambda_child
    assert np.allclose(tau, expected)


def test_example_pi_update() -> None:
    # Top-down update: parent belief, previous tau from self, link matrix
    parent_belief  = np.array([0.6, 0.4])
    tau_from_self  = np.array([0.5, 0.5])    # last message this child sent to parent
    M_self_to_par  = np.array([[0.7, 0.3], [0.4, 0.6]])
    pi_self = update_pi_from_parent(parent_belief, tau_from_self, M_self_to_par)
    assert abs(pi_self.sum() - 1.0) < 1e-9


def test_example_storage_ops() -> None:
    # Storage and operation counts for a 3-ary tree with 4 states per node
    stats = PropagationStats(n_states=4, n_children=3)
    assert stats.storage_per_node == 4*4 + 3*4 + 2*4    # 36
    assert stats.ops_per_update   == 2*4*4 + 3*4 + 2*4  # 52


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: polytrees (multiply-connected graphs with multiple parents) — the paper
#            confines itself to trees (singly connected); Pearl extended to polytrees
#            in his 1988 book, and loopy belief propagation came later still
# uncovered: proof of correctness by induction (§"A Summary of Proofs") — the inductive
#            argument that λ and π reach correct values at equilibrium; mathematical
#            proof, not illuminated by code
# uncovered: continuous (Gaussian) variable extension — paper focuses on discrete;
#            the Gaussian case was worked out by Weiss and Freeman (2001)
# uncovered: HEARSAY / blackboard architecture motivation — Pearl cites HEARSAY as the
#            inspiration for the distributed asynchronous control model; historical
#            context, not a technical concept to code
