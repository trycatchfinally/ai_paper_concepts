"""
Garg et al. (2022) — "What Can Transformers Learn In-Context? A Case Study of Simple Function Classes"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable
import numpy as np


# ── In-Context Learning of a Function Class (§1, Equation 1) ─────────────────

@dataclass
class FunctionClassICLSetup:
    """Formal definition of the ICL-of-a-function-class problem (§1).

    A model M can in-context learn function class F up to ε if:
        E_P [ ℓ( M(P), f(x_query) ) ] ≤ ε

    where P = (x_1, f(x_1), …, x_k, f(x_k), x_query)
    is drawn from D_F (function distribution) × D_X (input distribution).
    """
    input_dim:   int     # paper: d  (default 20 for linear experiments)
    context_len: int     # paper: k  (number of in-context examples)
    epsilon:     float   # paper: ε  (error target)


# ── Prompt Structure ───────────────────────────────────────────────────────────

@dataclass
class ICLPrompt:
    """A single training/evaluation prompt  P = (x_1, y_1, …, x_k, y_k, x_query).

    The model predicts f(x_query) after seeing k (input, output) pairs.
    Paper §2: inputs and outputs are real-valued vectors, not tokens.
    """
    xs:      np.ndarray   # shape (k, d)   — in-context inputs  x_1 … x_k
    ys:      np.ndarray   # shape (k,)     — in-context outputs y_i = f(x_i)
    x_query: np.ndarray   # shape (d,)     — query input x_{k+1}


# ── Function Classes (§3–§5) ──────────────────────────────────────────────────

class FunctionClass(Enum):
    """Function classes studied in the paper (§1, §4, §5)."""
    LINEAR            = auto()   # f(x) = w^T x,  w ~ N(0, I_d)
    SPARSE_LINEAR     = auto()   # f(x) = w^T x,  w has at most s non-zero coords
    TWO_LAYER_RELU_NN = auto()   # two-layer ReLU net with 100 hidden units
    DECISION_TREE     = auto()   # decision tree of depth 4


@dataclass
class LinearFunctionSampler:
    """Sample random linear functions  f(x) = w^T x  with  w ~ N(0, I_d)  (§3)."""
    input_dim: int   # paper: d

    def sample_function(self, rng: np.random.Generator) -> np.ndarray:
        """Returns weight vector w ∈ R^d."""
        return rng.normal(0, 1, self.input_dim)      # paper: w ~ N(0, I_d)

    def evaluate(self, w: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(w, x))                   # paper: y_i = w^T x_i


@dataclass
class SparseFunctionSampler:
    """3-sparse linear functions: w has exactly s=3 non-zero coordinates (§4)."""
    input_dim:  int
    sparsity:   int = 3          # paper: "3-sparse linear functions"

    def sample_function(self, rng: np.random.Generator) -> np.ndarray:
        w = np.zeros(self.input_dim)
        idx = rng.choice(self.input_dim, size=self.sparsity, replace=False)
        w[idx] = rng.normal(0, 1, self.sparsity)
        return w                                     # paper: sparse weight vector


# ── Prompt Generation (§2) ────────────────────────────────────────────────────

def generate_prompt(
    sampler:  LinearFunctionSampler,
    rng:      np.random.Generator,
    k:        int,                     # paper: number of in-context examples
) -> tuple[ICLPrompt, np.ndarray]:     # returns (prompt, w) for evaluation
    """Sample a single training/evaluation prompt (§2, Figure 1).

    For each prompt:
      1. Sample f ~ D_F  (here: linear w ~ N(0, I_d))
      2. Sample x_1, …, x_{k+1} ~ D_X  (isotropic Gaussian)
      3. Compute y_i = f(x_i)
    """
    w  = sampler.sample_function(rng)
    xs = rng.normal(0, 1, (k, sampler.input_dim))   # paper: x_i ~ N(0, I_d)
    ys = xs @ w                                      # paper: y_i = w^T x_i
    xq = rng.normal(0, 1, sampler.input_dim)
    return ICLPrompt(xs=xs, ys=ys, x_query=xq), w


# ── Training Objective (§2, Equation 2) ───────────────────────────────────────

def icl_training_objective(
    model:    Callable[[ICLPrompt], float],
    prompts:  list[tuple[ICLPrompt, np.ndarray]],   # (prompt, w) pairs
    sampler:  LinearFunctionSampler,
) -> float:
    """Equation 2: min_θ E_P [ (1/(k+1)) Σ_{i=0}^{k} ℓ(M_θ(P^i), f(x_{i+1})) ]

    Training simultaneously supervises the model at every prompt prefix P^i,
    where P^i contains i in-context examples + the (i+1)-th query.
    """
    total_loss = 0.0
    for prompt, w in prompts:
        pred = model(prompt)
        target = sampler.evaluate(w, prompt.x_query)
        total_loss += (pred - target) ** 2           # paper: squared error ℓ
    return total_loss / max(len(prompts), 1)


# ── Baselines (§3) ────────────────────────────────────────────────────────────

def least_squares_predict(prompt: ICLPrompt) -> float:
    """Optimal estimator for linear regression; serves as the lower bound on error (§3).

    Paper: the trained Transformer achieves error comparable to OLS.
    """
    k, d = prompt.xs.shape
    if k < d:
        # underdetermined: use minimum-norm (pseudo-inverse) solution
        w_hat, _, _, _ = np.linalg.lstsq(prompt.xs, prompt.ys, rcond=None)
    else:
        w_hat, _, _, _ = np.linalg.lstsq(prompt.xs, prompt.ys, rcond=None)
    return float(prompt.x_query @ w_hat)


def knn_predict(prompt: ICLPrompt, k: int = 3) -> float:
    """k-Nearest Neighbors baseline: average y_i for the n closest x_i (§3)."""
    dists    = np.linalg.norm(prompt.xs - prompt.x_query, axis=1)
    top_k    = np.argsort(dists)[:k]
    return float(np.mean(prompt.ys[top_k]))


# ── Curriculum Learning (§2) ──────────────────────────────────────────────────

@dataclass
class CurriculumSchedule:
    """Gradual increase in function complexity during training (§2).

    Initialized with simple functions (low-dimensional subspace); complexity
    increases toward the full d-dimensional function class.
    Paper: curriculum "speeds up training drastically."
    """
    initial_effective_dim: int   # paper: low-dimensional subspace at start
    final_dim:             int   # paper: full input_dim at end of curriculum
    ramp_steps:            int   # training steps over which complexity grows


# ── Distribution-Shift Robustness (§3) ────────────────────────────────────────

@dataclass
class DistributionShiftExperiment:
    """Two forms of distribution shift studied in §3 (Generalization section).

    (i)  training-vs-inference prompt shift: e.g. noisy outputs at test time
    (ii) in-context vs query shift: e.g. examples in one orthant, query in another
    """
    shift_type: str         # "prompt_shift" | "in_context_query_shift"
    train_dist: str         # description of training distribution
    test_dist:  str         # description of test distribution


# ── Model Architecture Summary (§2) ───────────────────────────────────────────

@dataclass
class GPT2StyleTransformerSpec:
    """Architecture used in experiments (§2): decoder-only GPT-2 family (§2).

    12 layers, 8 heads, 256-dimensional embedding (9.5M parameters).
    Input: alternating x_i, f(x_i) vectors mapped via learnable linear projection.
    Output: scalar prediction via learnable linear head.
    """
    num_layers:  int = 12
    num_heads:   int = 8
    embed_dim:   int = 256
    param_count: int = 9_500_000


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_prompt_generation() -> None:
    # verifies shape of generated prompts for d=20, k=16
    rng     = np.random.default_rng(42)
    sampler = LinearFunctionSampler(input_dim=20)
    prompt, w = generate_prompt(sampler, rng, k=16)
    assert prompt.xs.shape == (16, 20)
    assert prompt.ys.shape == (16,)
    assert prompt.x_query.shape == (20,)
    assert w.shape == (20,)


def test_example_least_squares_baseline() -> None:
    # OLS on a d=3 problem with k≥d should give low error
    rng  = np.random.default_rng(7)
    w    = np.array([1.0, -2.0, 0.5])
    xs   = rng.normal(size=(10, 3))
    ys   = xs @ w
    xq   = rng.normal(size=(3,))
    prompt = ICLPrompt(xs=xs, ys=ys, x_query=xq)
    pred   = least_squares_predict(prompt)
    target = float(xq @ w)
    assert abs(pred - target) < 1e-8


def test_example_sparse_sampler() -> None:
    # sparse weight vector has exactly s=3 non-zeros
    rng     = np.random.default_rng(0)
    sampler = SparseFunctionSampler(input_dim=20, sparsity=3)
    w       = sampler.sample_function(rng)
    assert w.shape == (20,)
    assert np.sum(w != 0) == 3


def test_example_curriculum_schedule() -> None:
    # illustrates curriculum going from dim=1 to dim=20 over 10k steps
    curriculum = CurriculumSchedule(
        initial_effective_dim=1,
        final_dim=20,
        ramp_steps=10_000,
    )
    assert curriculum.final_dim == 20


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: two-layer ReLU NN and decision tree samplers — complex internals; results reported at level of comparison with baselines
# uncovered: Lasso baseline — standard algorithm; not novel to paper
# uncovered: model capacity scaling experiments (§5) — empirical sweep; no new structural concepts
# uncovered: exact Transformer forward pass — standard GPT-2 architecture; not the paper's contribution
