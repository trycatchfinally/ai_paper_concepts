"""
Wang et al. (2022) — "Interpretability in the Wild: a Circuit for Indirect Object
Identification in GPT-2 small"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

import numpy as np

# ── Task definition ────────────────────────────────────────────────────────────

class TokenRole(Enum):
    IO   = "indirect_object"  # paper: IO — the name to predict at END
    S1   = "subject_first"    # paper: S1 — first occurrence of subject
    S2   = "subject_second"   # paper: S2 — second occurrence of subject
    END  = "end_position"     # paper: END — final token position, where prediction is read

@dataclass
class IOISentence:
    """One IOI (indirect object identification) sample. §2 Task description.

    Example: "When Mary and John went to the store, John gave a drink to [Mary]"
    The model must predict IO given that S is duplicated.
    """
    io_name:   str           # indirect object — should be predicted at END
    subj_name: str           # subject — appears twice (S1, S2); should be suppressed
    template:  str = ""      # one of 15 templates used to generate pIOI distribution

# ── Metrics ───────────────────────────────────────────────────────────────────

class IOIMetrics(NamedTuple):
    """Two metrics used to quantify GPT-2 small performance on IOI. §2."""
    logit_difference: float   # logit(IO) − logit(S); positive = correct; mean=3.56 on GPT-2 small
    io_probability:   float   # absolute probability of IO token; mean=0.49 on GPT-2 small

# ── Transformer building blocks ───────────────────────────────────────────────

@dataclass
class AttentionHead:
    """One attention head in GPT-2 small. §2 Transformer architecture.

    GPT-2 small: 12 layers × 12 heads. Each head is indexed (layer, head).
    W_QK  = W_Q @ W_K.T   — query-key matrix; controls attention pattern A (N×N)
    W_OV  = W_O @ W_V     — output-value matrix; controls what is written to residual stream
    """
    layer: int
    head:  int
    d_model:  int = 768   # paper: d — model dimension for GPT-2 small
    d_head:   int = 64    # paper: d/H — head dimension (768 / 12)

    # Low-rank factored weight matrices (shape: d_model × d_model each)
    W_QK: np.ndarray = field(default_factory=lambda: np.zeros((768, 768)))  # paper: W^{i,j}_{QK}
    W_OV: np.ndarray = field(default_factory=lambda: np.zeros((768, 768)))  # paper: W^{i,j}_{OV}

@dataclass
class ResidualStream:
    """Residual stream: the running sum that all heads read from and write to. §2.

    Shape: (N, d) where N = sequence length, d = 768.
    Every attention head adds its output; MLPs also read/write to this stream.
    """
    activations: np.ndarray  # shape: (seq_len, d_model)

# ── Circuit abstraction ────────────────────────────────────────────────────────

class HeadClass(Enum):
    """Seven functional classes of heads in the IOI circuit. §3 / Fig 2.

    The circuit contains 26 heads (1.1% of all (head, position) pairs) organised into
    these seven classes which together implement the three-step IOI algorithm.
    """
    PREVIOUS_TOKEN    = "previous_token"    # attend to prior token; move positional info
    INDUCTION         = "induction"         # sequence-completion heads (Elhage 2021)
    DUPLICATE_TOKEN   = "duplicate_token"   # step 1: detect S1 ← S2 (S is duplicated)
    S_INHIBITION      = "s_inhibition"      # step 2: inhibit NMH from attending to S
    NAME_MOVER        = "name_mover"        # step 3: copy IO to END (positive mover)
    BACKUP_NAME_MOVER = "backup_name_mover" # redundant NMH; activates only when NMH ablated
    NEGATIVE_NAME_MOVER = "negative_name_mover"  # write in direction *opposite* to correct answer

@dataclass
class Circuit:
    """A subgraph of the model's computational graph responsible for a behaviour. §2.1.

    The IOI circuit = 26 (head, token-position) nodes wired together.
    C(x) is evaluated by knocking out all nodes not in the circuit (M \\ C).
    """
    heads: list[tuple[int, int]]  # list of (layer, head) pairs in the circuit
    head_classes: dict[tuple[int, int], HeadClass] = field(default_factory=dict)

    def size_fraction(self, total_head_positions: int) -> float:
        """Fraction of (head, position) pairs covered by this circuit."""
        return len(self.heads) / total_head_positions

# ── Knockout / ablation mechanism ─────────────────────────────────────────────

class AblationMethod(Enum):
    """How to 'knock out' (zero out) a node. §2.1."""
    ZERO    = "zero_ablation"   # naïve: set output to 0; biases interpretation
    MEAN    = "mean_ablation"   # replace with mean activation over reference distribution
                                # paper uses mean over pABC (three-name distribution)

@dataclass
class Knockout:
    """Remove a set of nodes from the computational graph. §2.1.

    mean_ablation uses pABC distribution (three random names, no IOI structure)
    so that name-specific information is zeroed but grammatical structure is preserved.
    Template-stratified means are used to preserve per-template grammatical roles.
    """
    nodes:  set[tuple[int, int, TokenRole]]  # (layer, head, token_position) triples
    method: AblationMethod = AblationMethod.MEAN

# ── Path patching (causal intervention) ───────────────────────────────────────

@dataclass
class PathPatch:
    """Causal intervention used to discover the circuit. §3 / Fig 1.

    Run model on xorig (original input) and xnew (corrupted input).
    Patch a specific edge (path) from xorig into the xnew computation.
    Observe change in logit_difference to measure that edge's causal importance.

    The paper introduces path patching as a more targeted alternative to activation patching:
    it patches the *message* along a particular path, not the full activation of a node.
    """
    source_node:   tuple[int, int]  # (layer, head) sending the message
    target_node:   tuple[int, int]  # (layer, head) receiving the message
    x_orig:        IOISentence = field(default_factory=lambda: IOISentence("", ""))
    x_new:         IOISentence = field(default_factory=lambda: IOISentence("", ""))

    def causal_effect(self) -> float:
        """Change in logit_difference when this path is patched. Stub — not the paper's focus."""
        return 0.0

# ── Circuit validation criteria ────────────────────────────────────────────────

class CircuitCriteria(NamedTuple):
    """Three quantitative criteria for validating a circuit explanation. §4.

    faithfulness: C(x) performs the task as well as the full model M(x).
    completeness: C contains all nodes necessary for the task.
    minimality:   C contains no nodes irrelevant to the task.

    The paper's circuit passes faithfulness but has remaining gaps in completeness/minimality,
    partly because backup NMH are only recruited when primary NMH are ablated.
    """
    faithfulness:  float   # |logit_diff(C) - logit_diff(M)| / logit_diff(M); lower = more faithful
    completeness:  float   # performance drop when circuit nodes are removed from full model
    minimality:    float   # performance drop when non-circuit nodes are added to circuit

# ── The three-step IOI algorithm ───────────────────────────────────────────────

def ioi_algorithm_step1_detect_duplicate(
    s1_position: int,
    s2_position: int,
    duplicate_token_heads: list[tuple[int, int]],
) -> int:
    """Duplicate Token Heads attend S2 → S1 and write S1's *position* to the stream. §3.

    paper: DTHs are active at S2, attend primarily to S1 (the earlier same-name token),
    and write positional information about the duplicate into the residual stream.
    Key heads: (0, 1), (3, 0).
    """
    # attend from S2 to S1; write position(S1) into residual stream
    return s1_position

def ioi_algorithm_step2_inhibit_subject(
    s_inhibition_heads: list[tuple[int, int]],
    end_position: int,
) -> np.ndarray:
    """S-Inhibition Heads read S2's position and suppress NMH attention to S. §3.

    paper: SIHs are active at END, attend to S2, and write into the *query* of
    Name Mover Heads — reducing their attention to S1 and S2 positions.
    Key heads: (7, 3), (7, 9), (8, 6), (8, 10).
    """
    inhibition_signal: np.ndarray = np.zeros(768)  # written to residual stream at END
    # inhibits NMH query so that NMH attends IO > S1, S2
    return inhibition_signal

def ioi_algorithm_step3_copy_io(
    name_mover_heads: list[tuple[int, int]],
    inhibition_signal: np.ndarray,
) -> str:
    """Name Mover Heads copy the IO token to END via W_OV. §3.

    paper: NMHs are active at END, attend to names in context.
    After SIH inhibition, attention to IO > attention to S1/S2.
    W_OV projects attended value into unembedding space to boost IO logit.
    Key heads: (9, 9), (9, 6), (10, 0).
    """
    io_token: str = ""   # the name token that NMH copies to output
    return io_token

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ioi_sentence() -> None:
    # illustrates the IOI task structure: IO vs subject roles
    s = IOISentence(io_name="Mary", subj_name="John",
                    template="When {IO} and {S} went to the store, {S} gave a drink to")
    assert s.io_name == "Mary"
    assert s.subj_name == "John"

def test_example_head_class_assignment() -> None:
    # shows that the 26-head circuit groups into 7 functional classes
    circuit = Circuit(
        heads=[(9, 9), (9, 6), (10, 0), (7, 3), (7, 9), (3, 0), (0, 1)],
        head_classes={
            (9, 9): HeadClass.NAME_MOVER,
            (9, 6): HeadClass.NAME_MOVER,
            (10, 0): HeadClass.NAME_MOVER,
            (7, 3): HeadClass.S_INHIBITION,
            (7, 9): HeadClass.S_INHIBITION,
            (3, 0): HeadClass.DUPLICATE_TOKEN,
            (0, 1): HeadClass.DUPLICATE_TOKEN,
        },
    )
    nmh_count = sum(1 for v in circuit.head_classes.values() if v == HeadClass.NAME_MOVER)
    assert nmh_count == 3

def test_example_mean_ablation_distribution() -> None:
    # illustrates why pABC (three-name) is preferred over pIOI for mean-ablation
    # pIOI has constant "one duplicated name" structure → would preserve task-relevant info
    # pABC has no duplicated name → ablating over it removes duplicate-detection signal
    ko = Knockout(
        nodes={(9, 9, TokenRole.END)},
        method=AblationMethod.MEAN,
    )
    assert ko.method == AblationMethod.MEAN

def test_example_circuit_validation() -> None:
    # illustrates the three criteria used to validate the 26-head IOI circuit
    criteria = CircuitCriteria(
        faithfulness=0.05,    # circuit recovers ~95% of full-model logit difference
        completeness=0.15,    # ablating circuit from full model: 15% residual task performance
        minimality=0.10,      # adding non-circuit nodes to circuit: 10% performance change
    )
    assert criteria.faithfulness < criteria.completeness  # faithfulness easier to satisfy

def test_example_backup_name_movers() -> None:
    # illustrates the redundancy insight: Backup NMHs are silent until primary NMHs are ablated
    # This complicates completeness checks — different structure emerges under ablation
    primary_nmh   = [(9, 9), (9, 6), (10, 0)]
    backup_nmh    = [(9, 0), (10, 7), (11, 10)]
    # backup heads only activate when primary heads are knocked out — §3 insight
    assert set(primary_nmh).isdisjoint(set(backup_nmh))

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: induction heads — paper documents they are used in unexpected ways in IOI;
#            their mechanism (attend to token T if T-1 matches current) is from Elhage 2021
# uncovered: attention pattern visualisation — W_QK projections onto embedding space;
#            code implementation is not the paper's conceptual contribution
# uncovered: pIOI template enumeration — 15 templates with random names, places, items;
#            the specific templates add no conceptual insight beyond task diversity
# uncovered: logit lens / direct logit attribution — weight of each head's W_OV contribution
#            to the IO logit; would require full forward-pass plumbing not shown here
# uncovered: negative name mover heads — write in the *opposite* direction; discovered but
#            mechanism not fully explained in the paper
