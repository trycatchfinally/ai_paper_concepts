"""
Meng et al. (2022) — "Locating and Editing Factual Associations in GPT"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── Knowledge representation ───────────────────────────────────────────────────

class KnowledgeTuple(NamedTuple):
    """A factual association stored in GPT. §2 / Fig 1.

    paper: t = (s, r, o) — subject, relation, object triple.
    Example: ("The Space Needle", "is located in the city of", "Seattle")
    Elicited by providing a natural-language prompt describing (s, r).
    """
    subject:  str   # paper: s — entity the fact is about
    relation: str   # paper: r — relation connecting subject to object
    object:   str   # paper: o — the fact to be recalled/predicted

# ── Transformer internals ─────────────────────────────────────────────────────

@dataclass
class TransformerLayer:
    """One transformer layer with attention and MLP sub-layers. §2 Eq 1.

    h_i^(l) = h_i^(l-1) + a_i^(l) + m_i^(l)

    paper uses GPT-J (6B) and GPT-2 XL (1.5B) as primary models.
    Hidden state h_i^(l) is a sum of all contributions at each layer l and token i.
    """
    layer_idx: int
    d_model:   int  # hidden dimension H

    # MLP parameterized by two matrices: W_fc (up-project) and W_proj (down-project)
    W_fc:   np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))  # paper: W_fc
    W_proj: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))  # paper: W_proj

    def mlp_output(self, h_prev: np.ndarray, a: np.ndarray) -> np.ndarray:
        """m_i^(l) = W_proj σ(W_fc γ(a_i^(l) + h_i^(l-1))). §2 Eq 1.

        σ = rectifying nonlinearity (GeLU in GPT-J)
        γ = normalizing nonlinearity (LayerNorm)
        """
        return np.zeros_like(h_prev)

# ── Causal tracing ─────────────────────────────────────────────────────────────

@dataclass
class CausalTrace:
    """Three-run procedure to locate decisive hidden states. §2.1 / Fig 1.

    Run 1 (clean): forward pass on original prompt → collect all h_i^(l).
    Run 2 (corrupted): add Gaussian noise ε ~ N(0, ν) to subject token embeddings
                       → collect corrupted activations h_i^(l*).
    Run 3 (corrupted-with-restoration): like run 2, but at one (token î, layer l̂)
                       restore the clean state h_î^(l̂) → measure if output recovers.

    Indirect Effect (IE) of state h_i^(l):
        IE = P*_clean[h_i^(l)](o) − P*(o)
    Average Indirect Effect (AIE) = mean IE over many facts.

    Key finding: middle-layer MLP states at the *last subject token* have highest AIE.
    This reveals the "early site" (middle MLP layers) vs "late site" (final token, last layers).
    """
    fact:           KnowledgeTuple
    noise_std:      float = 3.0  # ν = 3 × empirical std of embeddings (§2.1 footnote 4)

    def average_indirect_effect(
        self,
        token_idx: int,
        layer_idx: int,
    ) -> float:
        """Causal contribution of h_{token_idx}^{layer_idx} to correct prediction. Stub."""
        return 0.0

class CausalSite(NamedTuple):
    """A (token, layer) pair identified as causally important. §2.1 / Fig 2.

    paper labels two sites:
      early_site: middle layers (≈5–10 in GPT-J) at last subject token
                  → MLP activations dominate; this is where facts are "stored"
      late_site:  final layers at last token in sequence (expected, less novel)
                  → attention activations dominate
    """
    token_position: str   # "last_subject_token" or "last_token"
    layer_range:    tuple[int, int]  # (first_layer, last_layer) of the decisive site
    module:         str   # "mlp" or "attention"

# ── MLP as key-value memory ────────────────────────────────────────────────────

@dataclass
class MLPKeyValueMemory:
    """Interpretation of MLP weights as associative memories. §3 / conceptual model.

    Each MLP layer l can be viewed as storing key-value pairs:
      Key   k_i = W_fc row i   (maps input to "what fact is being recalled?")
      Value v_i = W_proj col i (maps to "what should be written to residual stream?")

    Recall: m = W_proj σ(W_fc h) ≈ Σ_i (k_i · h) * v_i  (for each active memory slot i)

    This framing motivates ROME: to edit a fact, update one key-value entry (k*, v*).
    """
    layer_idx:  int
    W_fc:   np.ndarray  # shape: (d_ffn, d_model) — key matrix
    W_proj: np.ndarray  # shape: (d_model, d_ffn) — value matrix

    def keys(self) -> np.ndarray:
        """Rows of W_fc — each row is one key vector. Shape: (d_ffn, d_model)."""
        return self.W_fc

    def values(self) -> np.ndarray:
        """Columns of W_proj — each col is one value vector. Shape: (d_model, d_ffn)."""
        return self.W_proj.T

# ── ROME: Rank-One Model Editing ──────────────────────────────────────────────

@dataclass
class ROMEEdit:
    """Rank-One Model Editing: update a single fact by changing one MLP layer. §3.

    paper: ROME = Rank-One Model Editing.
    Goal: change association (s, r, o) → (s, r, o*) for a new object o*.

    Method:
    1. Identify the decisive MLP layer l* via causal tracing.
    2. Compute a new value vector v* such that the model predicts o* for (s, r).
    3. Compute the subject's key vector k* = mean h_{last_subject}^(l*) over paraphrases of s.
    4. Update W_proj := W_proj + Δ where Δ is the rank-1 update:
         Δ = (v* - W_proj k*) k*^T / (C^{-1} k* · k*)
       Here C = K K^T (uncentered covariance of cached keys) acts as a Fisher preconditioner
       to preserve the MLP's behaviour on other facts.

    The rank-1 update minimally perturbs the rest of the weight matrix (§3 / Algorithm 1).
    """
    target_fact:     KnowledgeTuple   # (s, r, o*) — the desired new association
    original_fact:   KnowledgeTuple   # (s, r, o)  — the old association to overwrite
    decisive_layer:  int              # l* — MLP layer to edit (from causal tracing)

    # computed quantities
    key_vector:      np.ndarray = field(default_factory=lambda: np.zeros(1))   # paper: k*
    new_value:       np.ndarray = field(default_factory=lambda: np.zeros(1))   # paper: v*
    key_covariance:  np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))  # paper: C = KK^T

    def rank_one_delta(self) -> np.ndarray:
        """Rank-1 weight update Δ to W_proj. §3 Eq for model editing.

        Δ = (v* − W_proj k*) (C^{-1} k*)^T  / (k*^T C^{-1} k*)
        """
        return np.zeros_like(self.key_covariance)

# ── Evaluation datasets ────────────────────────────────────────────────────────

@dataclass
class CounterFactDataset:
    """New dataset of counterfactual assertions for evaluating model edits. §3.3.

    paper: CounterFact (CF) — difficult counterfactual assertions not observed in pretraining.
    Example: change "The Space Needle is in Seattle" → "The Space Needle is in Paris".

    Evaluation metrics test:
    - Specificity:    model still answers *other* facts correctly (not over-generalised)
    - Generalization: model applies the edit to paraphrases of the original prompt

    Previous fine-tuning and meta-learning methods sacrifice one for the other;
    ROME achieves both simultaneously (§3.4 main result).
    """
    entries: list[KnowledgeTuple] = field(default_factory=list)

class EditEvaluation(NamedTuple):
    """Evaluation scores for a model edit. §3.4.

    specificity:    probability that other unrelated facts remain unchanged after edit
    generalization: probability that rephrased versions of the edited fact are also updated
    """
    specificity:    float  # high = edit doesn't bleed into unrelated facts
    generalization: float  # high = edit transfers to paraphrases of the target fact

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_knowledge_tuple() -> None:
    # illustrates how a fact is represented as a (subject, relation, object) triple
    fact = KnowledgeTuple(
        subject="The Space Needle",
        relation="is located in the city of",
        object="Seattle",
    )
    assert fact.subject == "The Space Needle"

def test_example_causal_trace_sites() -> None:
    # illustrates the two causal sites discovered for GPT factual recall
    early_site = CausalSite(
        token_position="last_subject_token",
        layer_range=(5, 10),        # middle layers in GPT-J; Fig 2b
        module="mlp",               # MLP dominates the early site
    )
    late_site = CausalSite(
        token_position="last_token",
        layer_range=(25, 28),       # final layers; Fig 2c
        module="attention",         # attention dominates the late site
    )
    assert early_site.module == "mlp"
    assert late_site.module == "attention"

def test_example_mlp_key_value_interpretation() -> None:
    # illustrates the key-value memory framing: W_fc rows are keys, W_proj cols are values
    d_model, d_ffn = 4096, 16384   # approximate GPT-J dimensions
    mem = MLPKeyValueMemory(
        layer_idx=7,
        W_fc=np.zeros((d_ffn, d_model)),
        W_proj=np.zeros((d_model, d_ffn)),
    )
    assert mem.keys().shape == (d_ffn, d_model)
    assert mem.values().shape == (d_ffn, d_model)

def test_example_rome_edit() -> None:
    # illustrates ROME: a rank-1 update to one MLP layer changes one factual association
    edit = ROMEEdit(
        target_fact=KnowledgeTuple("The Space Needle", "is located in", "Paris"),
        original_fact=KnowledgeTuple("The Space Needle", "is located in", "Seattle"),
        decisive_layer=8,   # decisive middle-layer MLP (from causal tracing)
    )
    # Δ is rank-1: only one direction in W_proj weight space is modified
    assert edit.decisive_layer == 8

def test_example_specificity_vs_generalization() -> None:
    # illustrates the key evaluation trade-off that ROME resolves
    # fine-tuning: high generalization but low specificity (bleeds to other facts)
    # ROME: high on both, unlike prior methods (§3.4 Table 2)
    rome_result = EditEvaluation(specificity=0.79, generalization=0.77)
    finetune_result = EditEvaluation(specificity=0.34, generalization=0.85)
    assert rome_result.specificity > finetune_result.specificity
    assert rome_result.generalization > 0.70

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: zsRE benchmark evaluation — standard zero-shot relation extraction task;
#            comparison tables in §3.2 show ROME is competitive with prior methods
# uncovered: noise parameter ν selection — set to 3× empirical std of embeddings;
#            §2.1 footnote 4 and Appendix B.1 describe calibration
# uncovered: covariance matrix C estimation — computed from cached key activations
#            across a large sample of Wikipedia text; not conceptually central
# uncovered: direct effect (vs indirect effect) — found to be noisy and uninformative;
#            paper follows Vig et al. 2020 in focusing on indirect effect only
# uncovered: MEMIT (follow-on work) — extends ROME to batch edits across multiple layers;
#            mentioned in later citations, not in this paper
