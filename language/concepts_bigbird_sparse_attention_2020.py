"""
Zaheer et al. (2020) — "Big Bird: Transformers for Longer Sequences"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


# --- Generalized attention as a directed graph (Sec. 2, Eq. AT) ---

@dataclass
class AttentionGraph:
    """
    Directed graph D on n vertices (tokens).  Each directed edge (i, j) means
    query i attends to key j.  When D is the complete digraph this is full O(n^2)
    attention.  BigBird sparsifies D to O(n) edges.

    adjacency[i, j] = 1 iff query i attends to key j.
    """
    n: int
    adjacency: np.ndarray   # shape (n, n), dtype bool

    @classmethod
    def full(cls, n: int) -> "AttentionGraph":
        """Complete digraph — standard quadratic BERT attention."""
        return cls(n=n, adjacency=np.ones((n, n), dtype=bool))

    def neighbor_set(self, query_idx: int) -> list[int]:
        """N(i): the set of key indices that query i attends to."""
        return [j for j in range(self.n) if self.adjacency[query_idx, j]]


# --- BigBird attention pattern: three components (Sec. 2) ---

def random_attention_mask(n: int, r: int) -> np.ndarray:
    """
    Component 1: Random attention.
    Each query attends to r randomly chosen keys (Fig. 1a).
    Inspired by Erdős-Rényi random graphs, which have O(log n) diameter —
    information can flow between any two nodes in few hops.
    """
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        chosen = np.random.choice(n, size=r, replace=False)
        mask[i, chosen] = True
    return mask


def sliding_window_mask(n: int, w: int) -> np.ndarray:
    """
    Component 2: Local sliding window attention (Fig. 1b).
    Each query i attends to tokens in [i - w//2, i + w//2].
    Captures locality of reference — neighboring tokens share most information.
    Inspired by Watts-Strogatz small-world graphs which balance locality and connectivity.
    """
    mask = np.zeros((n, n), dtype=bool)
    half = w // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        mask[i, lo:hi] = True
    return mask


def global_attention_mask_itc(n: int, global_indices: list[int]) -> np.ndarray:
    """
    Component 3 — BigBird-ITC (Internal Transformer Construction, Sec. 2).
    Some EXISTING tokens are designated 'global': they attend to all tokens
    AND all tokens attend to them.  A(i, :) = 1 and A(:, i) = 1 for i in global_indices.
    """
    mask = np.zeros((n, n), dtype=bool)
    for g in global_indices:
        mask[g, :] = True    # global token attends to everyone
        mask[:, g] = True    # everyone attends to global token
    return mask


def global_attention_mask_etc(n: int, g: int) -> np.ndarray:
    """
    Component 3 — BigBird-ETC (Extended Transformer Construction, Sec. 2).
    g extra 'global' tokens are PREPENDED to the sequence (like additional CLS tokens).
    Total sequence length becomes n + g.

    Returns (n+g) x (n+g) boolean mask.
    The first g rows and columns are fully attended — all others follow the sparse pattern.
    """
    total = n + g
    mask = np.zeros((total, total), dtype=bool)
    # global tokens attend to everything and everything attends to them
    mask[:g, :] = True
    mask[:, :g] = True
    return mask


def bigbird_attention_mask(
    n: int,
    r: int,           # number of random keys per query
    w: int,           # sliding window width
    global_indices: list[int],
) -> np.ndarray:
    """
    Full BigBird attention mask: union of random + sliding window + global (Fig. 1d).
    Complexity is O(n*(r + w + g)) = O(n) for fixed r, w, g.
    """
    mask = (
        random_attention_mask(n, r)
        | sliding_window_mask(n, w)
        | global_attention_mask_itc(n, global_indices)
    )
    return mask  # type: ignore[no-any-return]


def sparsity_ratio(mask: np.ndarray) -> float:
    """Fraction of (query, key) pairs that are attended — 1.0 for full attention."""
    return float(mask.sum()) / mask.size


# --- Star graph and universal approximation (Sec. 3.2, Theorem 1) ---

def star_graph(n: int) -> AttentionGraph:
    """
    Star graph S centered at node 0 (the global token, Def. 1).
    Node 0 attends to all others; all others attend to node 0.
    Theorem 1: any sparse attention graph CONTAINING S is a universal approximator
    of continuous sequence-to-sequence functions.
    """
    adj = np.zeros((n, n), dtype=bool)
    adj[0, :] = True    # center attends to all leaves
    adj[:, 0] = True    # all leaves attend to center
    return AttentionGraph(n=n, adjacency=adj)


def contains_star(graph: AttentionGraph) -> bool:
    """
    Check if graph D contains the star graph S centered at node 0.
    Sufficient condition for universal approximation (Theorem 1, Sec. 3.2).
    """
    # node 0 must attend to all others
    if not graph.adjacency[0, :].all():
        return False
    # all others must attend to node 0
    if not graph.adjacency[:, 0].all():
        return False
    return True


# --- Turing completeness (Sec. 3.3) ---

def sparse_encoder_decoder_is_turing_complete() -> str:
    """
    BigBird's theoretical result: a sparse encoder + sparse decoder can simulate
    any Turing Machine (under arbitrary-precision assumption, same as Pérez et al. 2019).

    Key insight: full attention is NOT necessary for Turing completeness.
    The proof adapts Pérez et al.'s construction but replaces their addressing scheme
    (which used full attention to point into tape history) with a sparse alternative
    using global tokens to propagate information across the sequence.

    This function is a documentation stub — the result is existential, not algorithmic.
    """
    return "Sparse encoder-decoder BigBird is Turing complete (Theorem 2, Sec. 3.3)"


# --- Lower bound: sparse attention is not always equivalent (Sec. 3.4) ---

def furthest_vector_task_note() -> str:
    """
    Task 1 (Sec. 3.4): Given n unit vectors, find the furthest vector for each.

    Full attention solves this in O(1) layers (one pass of all-pairs inner products).
    Any sparse attention with O(n) edges requires Omega(n^{1-o(1)}) layers.

    This 'no free lunch' result follows from the Orthogonal Vector Conjecture (OVC).
    There is no code illustration that adds insight beyond the statement.
    """
    return (
        "Task requiring global min inner-product search needs O(1) full-attention "
        "layers but Omega(n) sparse-attention layers (OVC hardness, Prop. 1)"
    )


# --- Tests ---

def test_example_sliding_window_diagonal() -> None:
    """Diagonal entries (self-attention) must always be True in window mask."""
    mask = sliding_window_mask(n=8, w=3)
    assert mask.diagonal().all()


def test_example_bigbird_sparsity_less_than_full() -> None:
    """BigBird mask is strictly sparser than full attention for large n."""
    n = 64
    full_ratio = sparsity_ratio(np.ones((n, n), dtype=bool))
    bigbird_ratio = sparsity_ratio(bigbird_attention_mask(n=n, r=2, w=3, global_indices=[0]))
    assert bigbird_ratio < full_ratio


def test_example_star_graph_contains_star() -> None:
    """Star graph satisfies its own universal-approximation prerequisite."""
    sg = star_graph(n=10)
    assert contains_star(sg)


def test_example_etc_mask_shape() -> None:
    """ETC mask has shape (n+g, n+g)."""
    mask = global_attention_mask_etc(n=32, g=4)
    assert mask.shape == (36, 36)


def test_example_etc_global_rows_fully_attended() -> None:
    """First g rows and columns in ETC mask are entirely True."""
    g = 4
    mask = global_attention_mask_etc(n=32, g=g)
    assert mask[:g, :].all()
    assert mask[:, :g].all()


def test_example_random_attention_row_count() -> None:
    """Each row of random mask has exactly r True entries."""
    n, r = 20, 3
    mask = random_attention_mask(n=n, r=r)
    for i in range(n):
        assert int(mask[i].sum()) == r


# uncovered: block-sparse implementation details (App. D) — GPU kernel engineering, not theoretical
# uncovered: genomics application (Sec. 5) — domain-specific; same sparse attention applied to DNA sequences
# uncovered: NLP fine-tuning results (Tables 2-3) — empirical benchmarks, not new mechanism
# uncovered: full Turing completeness proof (App. B) — purely mathematical; code adds no insight
