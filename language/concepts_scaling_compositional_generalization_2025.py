"""
Redhardt, Akram & Schug (2025). Scaling can lead to compositional generalization.
NeurIPS 2025. arXiv:2507.07207.

NOTE: Learning artifact. Illustrates the paper's major contributions through
typed, runnable Python code using only the stdlib and numpy. Not production code.
"""
# fmt: off
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CompositionalTaskFamily:
    """
    Definition 2.1: a tuple (Z, C, p(z), p(x)).

    M   = number of task modules
    K   = number of active components per task (sparsity)
    The constituent space Z contains K-sparse binary vectors of length M,
    giving O(M^K) distinct tasks.
    """
    M: int   # total modules
    K: int   # active components per task

    @property
    def total_tasks(self) -> int:
        return math.comb(self.M, self.K)

    def sample_constituent(self, rng: np.random.Generator) -> np.ndarray:
        """Return a K-hot binary vector of length M."""
        z = np.zeros(self.M, dtype=float)
        indices = rng.choice(self.M, size=self.K, replace=False)
        z[indices] = 1.0
        return z


class TaskEncoding(NamedTuple):
    """Wraps a named task-encoding strategy and its linearity flag."""
    name: str
    is_linear: bool   # True if phi is a linear map of z


@dataclass
class ScalingResult:
    """Tracks compositional-generalisation R^2 and decoder R^2 for one run."""
    model_params: int
    num_training_tasks: int
    comp_gen_r2: float       # R^2 on held-out compositional tasks
    task_decoder_r2: float   # R^2 of linear probe on hidden activations


@dataclass
class DecodabilityCorrelation:
    """Pearson-style summary linking decoder quality to generation success."""
    task_family: str
    model_name: str
    constituent_decodability_f1: float   # average F1 across constituents
    generation_success_rate: float       # fraction of prompts correctly rendered


# ---------------------------------------------------------------------------
# Core mechanisms illustrated as functions
# ---------------------------------------------------------------------------

def hyperteacher_output(
    z: np.ndarray,
    modules: list[np.ndarray],
    readout: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """
    Equation (1): hyperteacher composition operator C(z).

    C(z)(x) = readout @ ReLU(sum_{k: z_k != 0} z_k * modules[k] @ x)

    A linear hypernetwork: K weight matrices are scaled by z and summed,
    producing a single-hidden-layer ReLU task network.  The number of
    distinct task functions is O(M^K) but the *generalising MLP* only
    needs O(M) neurons (Theorem 3.1).

    Args:
        z:       K-hot constituent vector of length M.
        modules: list of M weight matrices, each shape (H, I).
        readout: output projection, shape (O, H).
        x:       input vector, shape (I,).

    Returns:
        Task output vector of shape (O,).
    """
    hidden = np.zeros(modules[0].shape[0])  # shape (H,)
    for m_idx, scale in enumerate(z):
        if scale != 0.0:
            hidden += scale * (modules[m_idx] @ x)
    return readout @ np.maximum(hidden, 0.0)


def apply_task_encoding(
    z: np.ndarray,
    encoding: TaskEncoding,
    rng: np.random.Generator,
    *,
    Q: np.ndarray | None = None,
    fewshot_examples: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """
    Section 3.3: task encodings phi(z, r).

    Demonstrates that both linear (identity, orthogonal, language-like) and
    nonlinear (invertible NN, interval-shuffle, few-shot) encodings all lead
    to compositional generalisation at scale — the model internally linearises
    the task constituents regardless.

    Returns an encoded representation of z.
    """
    if encoding.name == "identity":
        return z.copy()

    if encoding.name == "orthogonal":
        assert Q is not None, "Orthogonal encoding requires matrix Q"
        return np.asarray(Q @ z)

    if encoding.name == "language":
        # Language descriptions are information-preserving; here we represent
        # each module as a learned embedding summed over active modules.
        M = len(z)
        embeddings = rng.standard_normal((M, M))
        return np.asarray((z[:, None] * embeddings).sum(axis=0))

    if encoding.name == "fewshot":
        # Few-shot: encode via (x, y) example pairs — nonlinear in z.
        assert fewshot_examples is not None
        return np.asarray(np.concatenate([np.concatenate([x, y]) for x, y in fewshot_examples]))

    # Fallback: return identity
    return z.copy()


def linear_decode_constituents(
    hidden_activations: np.ndarray,
    z_train: np.ndarray,
    h_train: np.ndarray,
) -> np.ndarray:
    """
    Section 4 / Theorem 4.1: linear decoder for task constituents.

    Fits a least-squares linear map from hidden activations to z, then
    applies it to a new hidden state.  The paper shows that models which
    compositionally generalise preserve z linearly in their representations,
    regardless of whether the task encoding itself was linear.

    Args:
        hidden_activations: hidden state for the query task, shape (H,).
        z_train:            constituent vectors seen at decoder-train time, (N, M).
        h_train:            corresponding hidden states, shape (N, H).

    Returns:
        Decoded constituent vector, shape (M,).
    """
    # Ordinary least squares: W = (H^T H)^{-1} H^T Z
    W: np.ndarray = np.linalg.lstsq(h_train, z_train, rcond=None)[0]
    return np.asarray(hidden_activations @ W)


def check_compositional_support(
    training_tasks: list[np.ndarray],
    M: int,
) -> dict[str, bool]:
    """
    Section 3.4: training distribution coverage conditions.

    compositional_support  — every module appears in at least one training task.
    connected_support      — no subset of modules appears solely in isolation
                             (approximated here: every pair of modules co-occurs).

    Violating either condition provably prevents compositional generalisation.
    """
    module_seen = np.zeros(M, dtype=bool)
    pair_seen: set[tuple[int, int]] = set()

    for z in training_tasks:
        active = np.where(z > 0)[0]
        module_seen[active] = True
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                pair_seen.add((int(active[i]), int(active[j])))

    compositional = bool(module_seen.all())

    # Connected: every pair of seen modules must co-occur at least once
    seen_modules = [m for m in range(M) if module_seen[m]]
    connected = all(
        (a, b) in pair_seen or (b, a) in pair_seen
        for i, a in enumerate(seen_modules)
        for b in seen_modules[i + 1:]
    )

    return {"compositional_support": compositional, "connected_support": connected}


def linear_neuron_bound(M: int, epsilon: float) -> int:
    """
    Theorem 3.1: upper bound on neurons needed for a generalising MLP.

    A ReLU MLP can approximate any hyperteacher to within epsilon error
    using O(1/sqrt(epsilon) + M) neurons — linear in M, not exponential.
    This means the generalising solution is far simpler than the memorising
    one (which requires exponential capacity), explaining why SGD finds it.
    """
    return math.ceil(1.0 / math.sqrt(epsilon)) + M


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_compositional_task_family_size() -> None:
    """Contribution 1: compositional families yield exponentially many tasks."""
    family = CompositionalTaskFamily(M=16, K=3)
    # C(16,3) = 560 distinct tasks from only M+K=19 parameters
    assert family.total_tasks == 560

    family_large = CompositionalTaskFamily(M=32, K=5)
    # Combinatorial explosion: C(32,5) = 201376
    assert family_large.total_tasks == math.comb(32, 5)

    # Doubling M roughly squares the task count (exponential in K)
    family_double = CompositionalTaskFamily(M=32, K=3)
    assert family_double.total_tasks > 4 * family.total_tasks


def test_example_hyperteacher_output_shape() -> None:
    """Equation (1): hyperteacher produces correct output shape."""
    rng = np.random.default_rng(0)
    M, K, I, H, O = 8, 2, 4, 16, 2
    modules = [rng.standard_normal((H, I)) for _ in range(M)]
    readout = rng.standard_normal((O, H))

    family = CompositionalTaskFamily(M=M, K=K)
    z = family.sample_constituent(rng)
    x = rng.uniform(-1, 1, size=I)

    y = hyperteacher_output(z, modules, readout, x)
    assert y.shape == (O,)
    # Different tasks (different z) produce different outputs
    z2 = family.sample_constituent(rng)
    y2 = hyperteacher_output(z2, modules, readout, x)
    assert not np.allclose(y, y2)


def test_example_linear_neuron_bound() -> None:
    """
    Theorem 3.1: neuron bound is linear in M, not exponential.

    The memorising solution needs O(M^K) neurons; the generalising solution
    needs only O(1/sqrt(eps) + M).  As M grows the ratio diverges, explaining
    why SGD discovers the compositionally generalising solution.
    """
    epsilon = 0.01
    for M in [8, 16, 32, 64]:
        generalising = linear_neuron_bound(M, epsilon)
        memorising = M ** 3   # K=3 for illustration
        # Generalising solution is always cheaper for large M
        assert generalising < memorising, f"M={M}: {generalising} >= {memorising}"

    # Bound is linear in M (doubling M adds at most M neurons)
    bound_16 = linear_neuron_bound(16, epsilon)
    bound_32 = linear_neuron_bound(32, epsilon)
    assert bound_32 - bound_16 == 16   # exactly M extra neurons


def test_example_task_encodings_are_information_preserving() -> None:
    """Section 3.3: different encodings preserve constituent information."""
    rng = np.random.default_rng(42)
    M = 8
    family = CompositionalTaskFamily(M=M, K=3)
    z = family.sample_constituent(rng)

    # Identity: trivially recoverable
    enc_id = apply_task_encoding(z, TaskEncoding("identity", True), rng)
    assert np.allclose(enc_id, z)

    # Orthogonal: recoverable via Q^T
    Q, _ = np.linalg.qr(rng.standard_normal((M, M)))
    enc_orth = apply_task_encoding(z, TaskEncoding("orthogonal", True), rng, Q=Q)
    z_recovered = Q.T @ enc_orth
    assert np.allclose(z_recovered, z, atol=1e-10)

    # Two distinct tasks must produce distinct encodings (injectivity)
    z2 = family.sample_constituent(rng)
    while np.array_equal(z2, z):
        z2 = family.sample_constituent(rng)
    enc_id2 = apply_task_encoding(z2, TaskEncoding("identity", True), rng)
    assert not np.allclose(enc_id, enc_id2)


def test_example_linear_decoder_recovers_constituents() -> None:
    """
    Theorem 4.1 + Section 4.1: task constituents are linearly decodable
    from hidden activations in models that compositionally generalise.

    We simulate this by using a known linear projection as a stand-in
    for a network's hidden representation.
    """
    rng = np.random.default_rng(7)
    M, H, N_train = 8, 32, 200
    family = CompositionalTaskFamily(M=M, K=2)

    # Simulate a model that internally linearises z: h = W_enc @ z + noise
    W_enc = rng.standard_normal((H, M))
    z_train = np.stack([family.sample_constituent(rng) for _ in range(N_train)])
    noise = rng.standard_normal((N_train, H)) * 0.05
    h_train = z_train @ W_enc.T + noise

    # Decode a held-out constituent
    z_query = family.sample_constituent(rng)
    h_query = W_enc @ z_query + rng.standard_normal(H) * 0.05

    z_hat = linear_decode_constituents(h_query, z_train, h_train)
    # Decoded values should be close to the true binary constituent
    correlation = float(np.corrcoef(z_hat, z_query)[0, 1])
    assert correlation > 0.9, f"Decoder correlation too low: {correlation:.3f}"


def test_example_compositional_support_conditions() -> None:
    """Section 3.4: support conditions gate compositional generalisation."""
    rng = np.random.default_rng(0)
    M = 6
    family = CompositionalTaskFamily(M=M, K=2)

    # --- Good distribution: all pairs covered ---
    all_pairs = [
        np.array([1.0 if i == a or i == b else 0.0 for i in range(M)], dtype=float)
        for a in range(M) for b in range(a + 1, M)
    ]
    result = check_compositional_support(all_pairs, M)
    assert result["compositional_support"] is True
    assert result["connected_support"] is True

    # --- Missing one module: violates compositional support ---
    # Remove all tasks involving module 0
    partial = [z for z in all_pairs if z[0] == 0]
    result_partial = check_compositional_support(partial, M)
    assert result_partial["compositional_support"] is False

    # --- Isolated module: violates connected support ---
    # Module 5 appears only alone (K=1), never co-occurring with others
    isolated_z = np.zeros(M)
    isolated_z[5] = 1.0
    isolated_tasks = all_pairs[:5] + [isolated_z]  # 5 covers modules 1-4 only
    # (modules 0..3 in first 5 pairs, module 5 isolated)
    result_isolated = check_compositional_support(isolated_tasks, M)
    # connected_support will be False because module 5 never co-occurs
    assert result_isolated["connected_support"] is False


def test_example_image_generation_decodability_correlation() -> None:
    """
    Section 4.2: constituent decodability correlates with image generation success.

    Simulates 10 task families with varying difficulty; harder families have
    lower both decodability and generation success, matching Figure 6.
    """
    rng = np.random.default_rng(99)
    n_families = 10

    # Simulate a monotone relationship with noise
    difficulty = np.linspace(0.2, 0.9, n_families)
    decodability = 1.0 - difficulty + rng.standard_normal(n_families) * 0.03
    gen_success = 1.0 - difficulty + rng.standard_normal(n_families) * 0.05

    records = [
        DecodabilityCorrelation(
            task_family=f"family_{i}",
            model_name="FLUX.1-dev",
            constituent_decodability_f1=float(np.clip(decodability[i], 0, 1)),
            generation_success_rate=float(np.clip(gen_success[i], 0, 1)),
        )
        for i in range(n_families)
    ]

    d_vals = np.array([r.constituent_decodability_f1 for r in records])
    g_vals = np.array([r.generation_success_rate for r in records])
    r2 = float(np.corrcoef(d_vals, g_vals)[0, 1] ** 2)
    # Paper reports R^2 of 0.49–0.76 across models
    assert r2 > 0.85, f"Simulated R^2={r2:.2f} unexpectedly low"


# ── Uncovered ──
# - Constructive proof of Theorem 3.1 (Appendix A.2): the actual MLP weight
#   construction that implements a hyperteacher with O(M) neurons.
# - Extension of Theorem 3.1 to deep hyperteachers (multiple hidden layers).
# - Theorem A.1 (connected-support necessity proof): formal identification
#   argument for hypernetwork teachers.
# - Theorem 4.1 proof (Appendix A.3): formal decodability-under-comp-gen bound.
# - Transformer vs MLP scaling comparison (Appendix B): transformers are more
#   data-efficient but MLPs suffice.
# - Compositional preference (grid-world RL) task family (Appendix B.1).
# - Interval-shuffle encoding (Algorithm 1): a specific nonlinear encoding.
# - Full image-composition evaluation pipeline (VLM judge + F1 scoring).
# - Simplicity bias / Kolmogorov-complexity framing of why SGD prefers the
#   linear-in-M generalising solution over the exponential memorising one.
