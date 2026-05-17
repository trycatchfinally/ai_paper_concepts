"""
Jain, Duin & Mao (2000). "Statistical Pattern Recognition: A Review."
IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(1), 4-37.

NOTE: Learning artifact. Illustrates the paper's major contributions through
typed, annotated Python code. Not production code — designed for reading and
running as tests.

The paper surveys the full pattern recognition pipeline:
  sensor -> preprocessing -> feature extraction/selection -> classifier design
It organises classifiers into four families (template matching, statistical,
syntactic/structural, neural networks) and covers density estimation, Bayes
decision theory, discriminant analysis, nearest-neighbour rules, support
vector machines, feature selection, and the curse of dimensionality.
"""
from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import NamedTuple, Sequence


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class Sample(NamedTuple):
    """A single labelled feature vector."""
    features: tuple[float, ...]
    label: int


@dataclass
class GaussianClass:
    """Parametric model for one class: mean vector + (diagonal) variance."""
    label: int
    mean: tuple[float, ...]
    variance: tuple[float, ...]   # diagonal of covariance matrix

    def __post_init__(self) -> None:
        assert len(self.mean) == len(self.variance)

    @property
    def d(self) -> int:
        return len(self.mean)


@dataclass
class TrainingSet:
    samples: list[Sample] = field(default_factory=list)

    def classes(self) -> set[int]:
        return {s.label for s in self.samples}

    def by_class(self, label: int) -> list[Sample]:
        return [s for s in self.samples if s.label == label]

    def n(self) -> int:
        return len(self.samples)


# ---------------------------------------------------------------------------
# Contribution 1 — Bayesian decision theory
#
# The paper presents the Bayes decision rule as the optimal framework:
# assign x to the class c* that maximises the posterior P(c|x).
# Under Gaussian class-conditionals and equal priors this reduces to
# assigning x to the nearest class mean (Euclidean in whitened space).
# ---------------------------------------------------------------------------

def _log_gaussian(x: tuple[float, ...], gc: GaussianClass) -> float:
    """Log of N(x ; mu, diag(sigma^2)) up to a constant."""
    d = gc.d
    log_det = sum(math.log(v) for v in gc.variance)
    mahal = sum(
        (xi - mu) ** 2 / var
        for xi, mu, var in zip(x, gc.mean, gc.variance)
    )
    return -0.5 * (d * math.log(2 * math.pi) + log_det + mahal)


def bayes_classify(
    x: tuple[float, ...],
    classes: Sequence[GaussianClass],
    priors: Sequence[float] | None = None,
) -> int:
    """
    Bayes (plug-in) classifier: argmax_c  log P(c) + log p(x|c).

    With equal priors and equal covariances, this is the nearest-mean rule.
    With different covariances, the decision boundary is quadratic (QDA).
    """
    if priors is None:
        priors = [1.0 / len(classes)] * len(classes)

    scores = [
        math.log(p) + _log_gaussian(x, gc)
        for gc, p in zip(classes, priors)
    ]
    return classes[scores.index(max(scores))].label


def test_example_bayes_equal_prior_nearest_mean() -> None:
    """
    With identical diagonal covariance, Bayes == nearest-mean.

    Two classes well-separated on the x-axis.
    """
    c0 = GaussianClass(label=0, mean=(0.0, 0.0), variance=(1.0, 1.0))
    c1 = GaussianClass(label=1, mean=(5.0, 0.0), variance=(1.0, 1.0))

    assert bayes_classify((1.0, 0.0), [c0, c1]) == 0   # closer to class 0
    assert bayes_classify((4.0, 0.0), [c0, c1]) == 1   # closer to class 1
    assert bayes_classify((2.5, 0.0), [c0, c1]) in (0, 1)  # on boundary


def test_example_bayes_unequal_prior_shifts_boundary() -> None:
    """
    A high prior for class 1 pulls the decision boundary toward class 0.

    The midpoint (2.5, 0) now classified as class 1 because prior dominates.
    """
    c0 = GaussianClass(label=0, mean=(0.0,), variance=(1.0,))
    c1 = GaussianClass(label=1, mean=(5.0,), variance=(1.0,))

    # Equal prior: midpoint is ambiguous; here equal goes to index 0
    label_equal = bayes_classify((2.5,), [c0, c1], priors=[0.5, 0.5])

    # High prior for class 1: midpoint should flip to class 1
    label_high1 = bayes_classify((2.5,), [c0, c1], priors=[0.01, 0.99])
    assert label_high1 == 1
    assert label_equal != label_high1 or label_equal == 0  # boundary shifted


def test_example_bayes_qda_nonlinear_boundary() -> None:
    """
    Unequal covariances produce a quadratic decision boundary (QDA).

    Class 1 has much larger variance, so near the origin class 0 dominates
    even though the means are the same distance away.
    """
    c0 = GaussianClass(label=0, mean=(0.0,), variance=(0.1,))  # tight
    c1 = GaussianClass(label=1, mean=(3.0,), variance=(9.0,))  # wide

    # Very close to class-0 mean — class 0 should win despite wide class 1
    assert bayes_classify((0.1,), [c0, c1]) == 0
    # Far from class-0 mean in class-1 territory
    assert bayes_classify((2.8,), [c0, c1]) == 1


# ---------------------------------------------------------------------------
# Contribution 2 — k-nearest-neighbour rule
#
# The paper discusses the 1-NN rule and its error bound: as n -> inf,
# the 1-NN error R converges to within [R*, 2R*(1-R*)] of the Bayes error R*.
# For k-NN the bound tightens. No parametric assumptions are required.
# ---------------------------------------------------------------------------

def _euclidean(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def knn_classify(
    x: tuple[float, ...],
    training: TrainingSet,
    k: int = 1,
) -> int:
    """k-nearest-neighbour classifier (break ties by lowest label)."""
    distances = sorted(
        training.samples,
        key=lambda s: _euclidean(x, s.features),
    )
    neighbours = distances[:k]
    votes: dict[int, int] = {}
    for s in neighbours:
        votes[s.label] = votes.get(s.label, 0) + 1
    return max(votes, key=lambda c: (votes[c], -c))


def test_example_knn_1nn_exact_recall() -> None:
    """1-NN recovers training labels perfectly (zero training error)."""
    ts = TrainingSet([
        Sample((0.0, 0.0), 0),
        Sample((1.0, 0.0), 1),
        Sample((0.0, 1.0), 0),
        Sample((1.0, 1.0), 1),
    ])
    for s in ts.samples:
        assert knn_classify(s.features, ts, k=1) == s.label


def test_example_knn_majority_vote_smooths_noise() -> None:
    """3-NN majority vote suppresses a single mislabelled neighbour."""
    ts = TrainingSet([
        Sample((0.0,), 0),
        Sample((0.1,), 0),
        Sample((0.15,), 1),   # noisy outlier near cluster 0
        Sample((5.0,), 1),
        Sample((5.1,), 1),
    ])
    # Query very close to (0.0,): 3 nearest are 0.0, 0.1, 0.15 -> vote 2:1 for 0
    assert knn_classify((0.05,), ts, k=3) == 0
    # 1-NN at (0.14,) is the noisy label=1 point -> misclassified
    assert knn_classify((0.14,), ts, k=1) == 1
    # 3-NN at (0.14,) corrects to 0
    assert knn_classify((0.14,), ts, k=3) == 0


# ---------------------------------------------------------------------------
# Contribution 3 — Feature selection and the curse of dimensionality
#
# The paper shows classification error can *increase* as more features are
# added when the training set is small relative to dimensionality (the
# "peaking" or Hughes phenomenon). The fix is feature selection.
#
# A simple wrapper criterion: leave-one-out error on a 1-NN classifier.
# The paper describes forward, backward, and branch-and-bound searches.
# ---------------------------------------------------------------------------

def leave_one_out_error(ts: TrainingSet, features: tuple[int, ...]) -> float:
    """LOO error rate of 1-NN on a feature subset (wrapper criterion)."""
    if ts.n() == 0:
        return 0.0
    errors = 0
    for i, s in enumerate(ts.samples):
        # Build leave-one-out training set
        loo = TrainingSet([t for j, t in enumerate(ts.samples) if j != i])
        xi = tuple(s.features[f] for f in features)
        pred = knn_classify(xi, TrainingSet([
            Sample(tuple(t.features[f] for f in features), t.label)
            for t in loo.samples
        ]))
        if pred != s.label:
            errors += 1
    return errors / ts.n()


def forward_feature_selection(
    ts: TrainingSet,
    max_features: int | None = None,
) -> tuple[int, ...]:
    """
    Greedy forward selection: add the feature that most reduces LOO error.

    Stops when adding more features no longer helps or max_features reached.
    """
    d = len(ts.samples[0].features) if ts.samples else 0
    if max_features is None:
        max_features = d
    selected: list[int] = []
    remaining = list(range(d))
    best_error = float("inf")

    for _ in range(min(max_features, d)):
        candidate_errors = {
            f: leave_one_out_error(ts, tuple(selected + [f]))
            for f in remaining
        }
        best_f = min(candidate_errors, key=lambda f: candidate_errors[f])
        if candidate_errors[best_f] < best_error:
            best_error = candidate_errors[best_f]
            selected.append(best_f)
            remaining.remove(best_f)
        else:
            break  # adding features no longer helps

    return tuple(selected)


def test_example_feature_selection_picks_discriminative_feature() -> None:
    """
    Feature 0 is pure noise; feature 1 is perfectly discriminative.
    Forward selection should pick feature 1 first.
    """
    import random
    rng = random.Random(42)
    samples = [
        Sample((rng.gauss(0, 1), float(label)), label)
        for label in [0, 0, 0, 1, 1, 1]
        for _ in range(1)
    ]
    ts = TrainingSet(samples)
    selected = forward_feature_selection(ts)
    assert selected[0] == 1, f"Expected feature 1 first, got {selected}"


def test_example_dimensionality_curse_peaking_phenomenon() -> None:
    """
    With very few training samples, adding a useless feature can raise LOO error.

    This mimics the 'peaking phenomenon' the paper discusses in Section IV-B.
    Two classes along feature 1; feature 0 is pure noise.
    """
    ts = TrainingSet([
        Sample((0.5, 0.0), 0),   # class 0 at feature-1 = 0
        Sample((-0.3, 0.1), 0),
        Sample((0.8, 5.0), 1),   # class 1 at feature-1 = 5
        Sample((-0.6, 4.9), 1),
    ])
    err_1d = leave_one_out_error(ts, (1,))        # only discriminative feature
    err_2d = leave_one_out_error(ts, (0, 1))      # add noise feature

    # 1-D should be perfect (or near-perfect); 2-D may be worse
    assert err_1d <= err_2d, (
        f"Expected 1-D error ({err_1d}) <= 2-D error ({err_2d})"
    )


# ---------------------------------------------------------------------------
# Contribution 4 — Template matching / nearest-prototype
#
# The simplest classifier: represent each class by a prototype (mean vector)
# and assign a test point to the nearest prototype. The paper describes this
# as the baseline before more sophisticated approaches.
# ---------------------------------------------------------------------------

def compute_class_means(ts: TrainingSet) -> dict[int, tuple[float, ...]]:
    """Compute the per-class mean prototype from training data."""
    means: dict[int, tuple[float, ...]] = {}
    for label in ts.classes():
        class_samples = ts.by_class(label)
        d = len(class_samples[0].features)
        mean = tuple(
            sum(s.features[i] for s in class_samples) / len(class_samples)
            for i in range(d)
        )
        means[label] = mean
    return means


def nearest_prototype_classify(
    x: tuple[float, ...],
    prototypes: dict[int, tuple[float, ...]],
) -> int:
    """Assign x to the class whose prototype is nearest (L2)."""
    return min(prototypes, key=lambda c: _euclidean(x, prototypes[c]))


def test_example_template_matching_nearest_prototype() -> None:
    """
    Two clusters in 2-D; nearest-prototype correctly classifies new points.
    Class 0 cluster centred at (0,0), class 1 at (10,10).
    """
    ts = TrainingSet([
        Sample((0.2, 0.1), 0),
        Sample((-0.1, 0.3), 0),
        Sample((9.8, 10.1), 1),
        Sample((10.2, 9.9), 1),
    ])
    protos = compute_class_means(ts)

    assert nearest_prototype_classify((0.5, 0.5), protos) == 0
    assert nearest_prototype_classify((9.5, 9.5), protos) == 1
    assert nearest_prototype_classify((5.0, 5.0), protos) in (0, 1)  # midpoint


# ---------------------------------------------------------------------------
# Contribution 5 — Linear discriminant analysis (Fisher's criterion)
#
# The paper reviews LDA as a supervised dimensionality reduction technique.
# Fisher's linear discriminant maximises the ratio of between-class scatter
# to within-class scatter (J = w^T S_B w / w^T S_W w).
# For the 2-class 1-D case the solution is w = S_W^{-1} (mu_1 - mu_0).
# ---------------------------------------------------------------------------

def _mean_1d(values: list[float]) -> float:
    return sum(values) / len(values)


def fisher_lda_1d(ts: TrainingSet, feature_pair: tuple[int, int]) -> tuple[float, float]:
    """
    Compute Fisher's LDA projection direction w for 2 classes in 2-D.

    Returns (w0, w1) such that projection = w0*x[f0] + w1*x[f1] is maximally
    discriminant.  Uses the closed-form w = S_W^{-1} (mu1 - mu0).
    Assumes exactly 2 classes labelled 0 and 1.
    """
    f0, f1 = feature_pair
    c0 = ts.by_class(0)
    c1 = ts.by_class(1)

    mu0 = (_mean_1d([s.features[f0] for s in c0]),
            _mean_1d([s.features[f1] for s in c0]))
    mu1 = (_mean_1d([s.features[f0] for s in c1]),
            _mean_1d([s.features[f1] for s in c1]))

    def scatter(samples: list[Sample], mu: tuple[float, float]) -> list[list[float]]:
        sw = [[0.0, 0.0], [0.0, 0.0]]
        for s in samples:
            d0 = s.features[f0] - mu[0]
            d1 = s.features[f1] - mu[1]
            sw[0][0] += d0 * d0
            sw[0][1] += d0 * d1
            sw[1][0] += d1 * d0
            sw[1][1] += d1 * d1
        return sw

    sw0 = scatter(c0, mu0)
    sw1 = scatter(c1, mu1)
    sw = [[sw0[i][j] + sw1[i][j] for j in range(2)] for i in range(2)]

    # S_W^{-1} (mu1 - mu0) via 2x2 inverse
    det = sw[0][0] * sw[1][1] - sw[0][1] * sw[1][0]
    if abs(det) < 1e-12:
        # Singular — fall back to difference of means
        return mu1[0] - mu0[0], mu1[1] - mu0[1]

    inv = [
        [ sw[1][1] / det, -sw[0][1] / det],
        [-sw[1][0] / det,  sw[0][0] / det],
    ]
    diff = (mu1[0] - mu0[0], mu1[1] - mu0[1])
    w0 = inv[0][0] * diff[0] + inv[0][1] * diff[1]
    w1 = inv[1][0] * diff[0] + inv[1][1] * diff[1]
    return w0, w1


def test_example_fisher_lda_axis_aligned() -> None:
    """
    Two classes separated only along x-axis; LDA direction should be (1, ~0).

    Class 0 at x~=0, class 1 at x~=5; y is pure noise.
    """
    import random
    rng = random.Random(0)
    c0 = [Sample((rng.gauss(0, 0.3), rng.gauss(0, 5.0)), 0) for _ in range(20)]
    c1 = [Sample((rng.gauss(5, 0.3), rng.gauss(0, 5.0)), 1) for _ in range(20)]
    ts = TrainingSet(c0 + c1)

    w0, w1 = fisher_lda_1d(ts, (0, 1))
    magnitude = math.sqrt(w0**2 + w1**2)
    w0n, w1n = w0 / magnitude, w1 / magnitude

    # x-component should dominate (|w0n| >> |w1n|)
    assert abs(w0n) > 0.9, f"Expected x-dominant direction, got ({w0n:.3f}, {w1n:.3f})"


# ---------------------------------------------------------------------------
# Contribution 6 — Support vector machine (large-margin linear classifier)
#
# The paper describes SVMs (Vapnik 1995) as finding the hyperplane that
# maximises the margin between classes.  For linearly separable data:
#   w* = argmin ||w||  s.t.  y_i (w·x_i + b) >= 1  for all i.
# Support vectors are the training points on the margin boundary.
# Here we implement the hard-margin primal check (not a full solver).
# ---------------------------------------------------------------------------

@dataclass
class LinearSVM:
    """Hard-margin linear SVM decision function: sign(w·x + b)."""
    w: tuple[float, ...]
    b: float

    def decision(self, x: tuple[float, ...]) -> float:
        return sum(wi * xi for wi, xi in zip(self.w, x)) + self.b

    def classify(self, x: tuple[float, ...]) -> int:
        return 1 if self.decision(x) >= 0 else -1

    def margin(self, ts: TrainingSet) -> float:
        """Geometric margin: min_i y_i * (w·x_i + b) / ||w||."""
        norm_w = math.sqrt(sum(wi**2 for wi in self.w))
        if norm_w == 0:
            return 0.0
        margins = [
            s.label * self.decision(s.features) / norm_w
            for s in ts.samples
        ]
        return min(margins)

    def support_vectors(self, ts: TrainingSet, tol: float = 1e-6) -> list[Sample]:
        """Return samples on or inside the margin (functional margin <= 1+tol)."""
        norm_w = math.sqrt(sum(wi**2 for wi in self.w))
        return [
            s for s in ts.samples
            if abs(s.label * self.decision(s.features) / norm_w
                   - self.margin(ts)) <= tol
        ]


def test_example_svm_linearly_separable_1d() -> None:
    """
    1-D problem: classes at {-2,-1} and {+1,+2}.
    Optimal hyperplane is at 0; margin = 1/||w||.
    """
    # Optimal: w=1, b=0, support vectors at ±1
    svm = LinearSVM(w=(1.0,), b=0.0)
    ts = TrainingSet([
        Sample((-2.0,), -1),
        Sample((-1.0,), -1),
        Sample(( 1.0,),  1),
        Sample(( 2.0,),  1),
    ])

    assert svm.classify((-0.5,)) == -1
    assert svm.classify(( 0.5,)) ==  1
    assert svm.margin(ts) == 1.0   # support vectors at ±1, ||w||=1


def test_example_svm_margin_maximisation() -> None:
    """
    The geometric margin equals min_i y_i (w·x_i) / ||w||, which is invariant
    to scaling w.  SVM maximises this geometric margin by minimising ||w||
    subject to functional margins >= 1.

    Two hyperplanes with the same direction but different scales:
      - svm_tight: w=2  -> functional margin at ±1 is 2, geometric margin 1
      - svm_wide:  w=1  -> functional margin at ±1 is 1, geometric margin 1
    Geometric margins are equal (correct: scaling w does not change the boundary).
    But svm_wide has smaller ||w||, so it satisfies the SVM constraint tighter.
    """
    ts = TrainingSet([
        Sample((-1.0,), -1),
        Sample(( 1.0,),  1),
    ])
    svm_tight = LinearSVM(w=(2.0,), b=0.0)
    svm_wide  = LinearSVM(w=(1.0,), b=0.0)

    # Geometric margin is invariant to scale
    assert abs(svm_tight.margin(ts) - svm_wide.margin(ts)) < 1e-9

    # But ||w|| is larger for svm_tight — SVM minimises this
    norm_tight = math.sqrt(sum(wi**2 for wi in svm_tight.w))
    norm_wide  = math.sqrt(sum(wi**2 for wi in svm_wide.w))
    assert norm_tight > norm_wide


# ---------------------------------------------------------------------------
# Contribution 7 — Clustering as unsupervised pattern recognition
#
# The paper covers unsupervised classification (clustering).  k-means is the
# canonical iterative algorithm; its objective is to minimise intra-cluster
# sum of squared distances to the centroid.
# ---------------------------------------------------------------------------

def _centroid(points: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
    d = len(points[0])
    return tuple(sum(p[i] for p in points) / len(points) for i in range(d))


def kmeans(
    points: Sequence[tuple[float, ...]],
    k: int,
    max_iter: int = 100,
    seed: int = 0,
) -> list[int]:
    """
    k-means clustering.  Returns cluster assignment for each point.

    Initialises by taking the first k distinct points as seeds.
    """
    import random
    rng = random.Random(seed)
    centroids = list(rng.sample(points, k))

    assignments = [0] * len(points)
    for _ in range(max_iter):
        new_assignments = [
            min(range(k), key=lambda c: _euclidean(p, centroids[c]))
            for p in points
        ]
        if new_assignments == assignments:
            break
        assignments = new_assignments
        for c in range(k):
            cluster_pts = [points[i] for i, a in enumerate(assignments) if a == c]
            if cluster_pts:
                centroids[c] = _centroid(cluster_pts)

    return assignments


def within_cluster_sse(
    points: Sequence[tuple[float, ...]],
    assignments: list[int],
    k: int,
) -> float:
    """Sum of squared distances from each point to its cluster centroid."""
    total = 0.0
    for c in range(k):
        cluster = [points[i] for i, a in enumerate(assignments) if a == c]
        if not cluster:
            continue
        cent = _centroid(cluster)
        total += sum(_euclidean(p, cent)**2 for p in cluster)
    return total


def test_example_kmeans_two_clear_clusters() -> None:
    """k-means with k=2 recovers two well-separated clusters."""
    pts = [(0.0,), (0.1,), (0.2,), (9.8,), (9.9,), (10.0,)]
    assignments = kmeans(pts, k=2)

    # The two groups must be separated
    group_a = {assignments[i] for i in range(3)}
    group_b = {assignments[i] for i in range(3, 6)}
    assert len(group_a) == 1 and len(group_b) == 1
    assert group_a != group_b


def test_example_kmeans_sse_decreases_with_correct_k() -> None:
    """
    SSE with the true k (2) should be lower than with k=1 (single centroid).

    This illustrates how k selection can use the SSE elbow criterion.
    """
    pts = [(0.0,), (0.2,), (9.8,), (10.0,)]
    a1 = kmeans(pts, k=1)
    a2 = kmeans(pts, k=2)
    sse1 = within_cluster_sse(pts, a1, 1)
    sse2 = within_cluster_sse(pts, a2, 2)
    assert sse2 < sse1


# ── Uncovered ──
# - Structural / syntactic pattern recognition (grammars, string edit distance)
# - Hidden Markov Models for sequential pattern recognition
# - Principal Component Analysis (PCA) for unsupervised feature extraction
# - Kernel methods / non-linear SVM (the kernel trick)
# - Mixture-of-Gaussians density estimation and EM algorithm
# - Receiver Operating Characteristic (ROC) analysis
# - Multi-layer perceptron / backpropagation (mentioned but not derived)
# - Error bounds: Bayes error, Chernoff bound, Bhattacharyya distance
# - Data preprocessing: normalisation, missing-value imputation
# - Specific applications surveyed: OCR, face recognition, speech, remote sensing
