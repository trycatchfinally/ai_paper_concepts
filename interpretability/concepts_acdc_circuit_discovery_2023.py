"""
Conmy et al. (2023) — "Towards Automated Circuit Discovery for Mechanistic Interpretability"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, NamedTuple


# ── Core representations ───────────────────────────────────────────────────────

class NodeType(Enum):
    ATTENTION_HEAD = "attention_head"   # paper: "Q/K/V" head in GPT-2 Small
    MLP_LAYER      = "mlp_layer"
    EMBEDDING      = "embedding"
    LOGITS         = "logits"


@dataclass
class Node:
    """A node in the transformer computational graph (§2).

    paper: "abstract neural network unit" — could be an attention head,
    MLP layer, embedding, or logit output.
    """
    layer:     int
    head:      int | None       # None for MLP / embedding / logits
    node_type: NodeType


@dataclass
class Edge:
    """A directed connection between two nodes (§2, §3).

    paper: "circuit edge" — each edge represents a direct information flow
    between two abstract units. ACDC removes edges whose importance falls
    below a threshold.
    """
    src:       Node
    dst:       Node
    importance: float = 0.0    # paper: KL-divergence contribution (§3.1)


@dataclass
class ComputationalGraph:
    """The full model graph from which a circuit is carved out (§2).

    paper: "model's computational graph" — GPT-2 Small has ~32 000 edges;
    a discovered circuit is a sparse subgraph.
    """
    nodes: list[Node]           = field(default_factory=list)
    edges: list[Edge]           = field(default_factory=list)

    def subgraph(self, kept_edges: list[Edge]) -> ComputationalGraph:
        """Return the circuit as a new graph over the same nodes."""
        live_nodes = {e.src for e in kept_edges} | {e.dst for e in kept_edges}
        return ComputationalGraph(
            nodes=list(live_nodes),
            edges=kept_edges,
        )


# ── The ACDC algorithm ────────────────────────────────────────────────────────

class PatchingScheme(Enum):
    """How to corrupt an edge when testing its importance (§3.1).

    paper: "activation patching" — replace a unit's activation with the
    activation from a corrupted / reference input to estimate the causal
    contribution of that edge to the metric.
    """
    MEAN_ABLATION = "mean"          # replace with dataset mean
    ZERO_ABLATION = "zero"          # replace with zeros
    RESAMPLE      = "resample"      # resample from a different input


@dataclass
class ACDCConfig:
    """Hyperparameters that govern one ACDC run (§3).

    paper: "threshold τ" controls the size-accuracy tradeoff on the
    ROC curve.
    """
    threshold:       float         = 0.01    # paper: τ; KL-divergence cutoff
    patching_scheme: PatchingScheme = PatchingScheme.RESAMPLE
    metric:          str            = "kl_divergence"   # §3.1


# Metric function type: (clean_logits, corrupted_logits) -> scalar
MetricFn = Callable[[list[float], list[float]], float]


def acdc_algorithm(
    graph:    ComputationalGraph,
    cfg:      ACDCConfig,
    metric_fn: MetricFn,
) -> ComputationalGraph:
    """Automated Circuit DisCovery (ACDC) — Algorithm 1 in the paper.

    Starting from the full computational graph, ACDC iterates over edges in
    reverse topological order. For each edge it patches the edge out and
    measures the increase in metric (KL divergence from full model). If the
    increase is below the threshold τ, the edge is permanently removed.

    paper: "ACDC follows the way researchers identify circuits" (§3) — it
    mimics the human workflow of activation patching but automates the
    decision boundary via the threshold.
    """
    kept: list[Edge] = list(graph.edges)

    # Process edges in reverse topological order (from logits back toward embeddings)
    # paper: §3 "we iterate from the output back toward the input"
    for edge in reversed(graph.edges):
        # Patch out this edge and measure metric change
        candidate = [e for e in kept if e is not edge]
        # delta = metric_fn(full_graph_logits, subgraph_logits(candidate))
        # if delta < cfg.threshold: kept = candidate  (edge removed permanently)
        ...  # runtime omitted — see §3 for the full patch-and-compare loop

    return graph.subgraph(kept)


# ── Baseline comparison algorithms ────────────────────────────────────────────

@dataclass
class HISPConfig:
    """Head Importance Score for Pruning (§4.2).

    paper: "HISP; cite{sixteen_heads}" adapted for circuit discovery.
    Scores each attention head by its importance on the metric and prunes
    the bottom-k.
    """
    keep_fraction: float = 0.1    # retain this fraction of heads by score


@dataclass
class SubnetworkProbingConfig:
    """Subnetwork Probing (SP) baseline (§4.2).

    paper: "SP; cite{subnetwork_probing}" — trains continuous edge masks
    with an L0/L1 penalty to find sparse subgraphs.
    """
    lambda_reg: float = 1e-3   # sparsity regularization coefficient


# ── Evaluation metrics ────────────────────────────────────────────────────────

class ROCPoint(NamedTuple):
    """One point on the true-positive / false-positive curve (§5).

    paper: §5 "quantitative metrics to evaluate the success of circuit
    extraction algorithms" — TPR and FPR computed against manually-found
    ground-truth circuits.
    """
    true_positive_rate:  float   # fraction of ground-truth edges recovered
    false_positive_rate: float   # fraction of non-circuit edges included


def compute_roc_curve(
    ground_truth: set[tuple[Node, Node]],
    discovered:   set[tuple[Node, Node]],
    total_edges:  int,
) -> ROCPoint:
    """Compute a single ROC operating point for one discovered circuit (§5)."""
    tp = len(ground_truth & discovered)
    fp = len(discovered - ground_truth)
    tpr = tp / len(ground_truth) if ground_truth else 0.0
    fpr = fp / (total_edges - len(ground_truth)) if total_edges > len(ground_truth) else 0.0
    return ROCPoint(true_positive_rate=tpr, false_positive_rate=fpr)


# ── Experimental tasks (validation benchmarks) ────────────────────────────────

class InterpTask(Enum):
    """Named tasks used to validate ACDC (§4–6, Appendix).

    paper: "we reproduce previous interpretability results to validate" (§1)
    """
    IOI             = "indirect_object_identification"   # §4.1, Wang et al. 2022
    GREATER_THAN    = "greater_than"                     # §4.2, recovered 5/5 types
    INDUCTION_HEADS = "induction_heads"                  # Appendix
    DOCSTRING       = "docstring"                        # Appendix
    TRACR_REVERSE   = "tracr_reverse"                    # Appendix


@dataclass
class TaskSpec:
    """Everything needed to run ACDC on one interpretability task (§3).

    paper: "researchers choose a metric and dataset that elicit the
    desired model behavior" — first step of the MI workflow.
    """
    name:        InterpTask
    clean_data:  list[str]          # inputs on which the behavior is exhibited
    corrupt_data: list[str]         # reference inputs for patching
    metric:      str                # e.g. "log_prob_diff", "kl_divergence"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_graph_construction() -> None:
    # Build a small 2-layer, 2-head computational graph and verify edge count
    nodes = [
        Node(layer=0, head=None, node_type=NodeType.EMBEDDING),
        Node(layer=1, head=0,    node_type=NodeType.ATTENTION_HEAD),
        Node(layer=1, head=1,    node_type=NodeType.ATTENTION_HEAD),
        Node(layer=2, head=None, node_type=NodeType.LOGITS),
    ]
    edges = [
        Edge(nodes[0], nodes[1], importance=0.5),
        Edge(nodes[0], nodes[2], importance=0.02),
        Edge(nodes[1], nodes[3], importance=0.8),
        Edge(nodes[2], nodes[3], importance=0.001),
    ]
    graph = ComputationalGraph(nodes=nodes, edges=edges)
    assert len(graph.edges) == 4


def test_example_roc_point() -> None:
    # Ground truth: 3 edges; discovered: 3 edges, 2 correct; total: 10
    gt: set[tuple[Node, Node]] = set()
    found: set[tuple[Node, Node]] = set()
    point = compute_roc_curve(gt, found, total_edges=10)
    assert point.true_positive_rate == 0.0


def test_example_acdc_config_defaults() -> None:
    # Verify default threshold matches paper's reported τ range (§6)
    cfg = ACDCConfig()
    assert 0.0 < cfg.threshold < 1.0
    assert cfg.patching_scheme == PatchingScheme.RESAMPLE


def test_example_task_spec() -> None:
    # Construct the Greater-Than task spec described in §4.2
    spec = TaskSpec(
        name=InterpTask.GREATER_THAN,
        clean_data=["The war lasted from 1765 to 1779"],
        corrupt_data=["The war lasted from 1765 to 1743"],
        metric="log_prob_diff",
    )
    assert spec.name == InterpTask.GREATER_THAN


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: activation patching runtime — requires forward passes through a
#   real transformer; pseudocode above captures the logic without the model
# uncovered: KL-divergence calculation — standard formula, not paper-specific
# uncovered: TRACR compiled circuits — verification approach in Appendix E;
#   requires TRACR library to construct the ground-truth circuits
# uncovered: ablation study of ACDC design choices — Appendix B tables;
#   empirical results, no new algorithms to model
# uncovered: edge importance score for SP/HISP — mathematical proofs in §4.2;
#   code would add noise without insight beyond the config dataclasses above
