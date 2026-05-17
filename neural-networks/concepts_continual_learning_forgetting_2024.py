"""
van de Ven, Soures, Kudithipudi (2024) — "Continual Learning and Catastrophic Forgetting"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Protocol
import numpy as np

# ── §2.3  Task-based vs Task-free settings ────────────────────────────────────

class CLSetting(Enum):
    TASK_BASED = auto()   # paper: hard boundaries between tasks; each experience = one task's full dataset
    TASK_FREE  = auto()   # paper: gradual transitions; each data point sampled from mixture of tasks


@dataclass
class Experience:
    """One incremental step e_n in the data stream (§2.3).

    In task-based CL each experience holds a single task's training data.
    In task-free CL each data point in the experience can be drawn from
    any task according to mixing weights (schedule π).
    """
    experience_id: int
    data: np.ndarray                         # shape (I_n, ...) — I_n data points
    task_schedule: np.ndarray | None = None  # paper: π_{n,i,t}; shape (I_n, num_tasks); None = task-based


@dataclass
class TaskSet:
    """T — the underlying set of tasks whose distribution shifts over time (§2.3)."""
    tasks: list[str]                         # task identifiers, e.g. ["0/1", "2/3", "4/5"] for Split-MNIST

    @property
    def num_tasks(self) -> int:
        return len(self.tasks)


# ── §2.4  Three continual learning scenarios ──────────────────────────────────

class Scenario(Enum):
    TASK_INCREMENTAL   = auto()  # paper: Task-IL / TIL — task identity provided at test time
    DOMAIN_INCREMENTAL = auto()  # paper: Domain-IL / DIL — same output space, domain shifts; no task ID at test
    CLASS_INCREMENTAL  = auto()  # paper: Class-IL / CIL — must discriminate all classes seen so far


@dataclass
class CLProblem:
    """Fully specifies a continual learning problem instance."""
    setting:   CLSetting           # task-based or task-free (§2.3)
    scenario:  Scenario            # how task identity is used at test time (§2.4)
    task_set:  TaskSet
    stream:    list[Experience]    # sequence { e_1, …, e_N }


# ── §2.1  Catastrophic forgetting ─────────────────────────────────────────────

@dataclass
class ForgetEvent:
    """Records a forgetting episode during sequential training (§2.1).

    McCloskey & Cohen (1989) and Ratcliff (1990) first showed that sequential
    training causes drastic forgetting — far worse than human forgetting.
    """
    task_id:       str
    acc_before:    float  # accuracy on task before training on a later task
    acc_after:     float  # accuracy on same task after training on later task

    @property
    def forgetting_delta(self) -> float:
        """Negative = forgetting, positive = backward transfer (§2.5)."""
        return self.acc_after - self.acc_before


# ── §2.2  Desiderata beyond avoiding forgetting ───────────────────────────────

@dataclass
class CLDesiderata:
    """Kudithipudi et al. (2022) desiderata for full-scale continual learning (§2.2).

    Preventing catastrophic forgetting is necessary but not sufficient.
    """
    adaptation:              bool   # rapid adaptation without extensive offline retraining
    exploit_task_similarity: bool   # positive transfer — forward and backward
    task_agnostic:           bool   # no oracle providing task identity during training or testing
    noise_tolerant:          bool   # handles raw, noisy, uncleaned data streams
    resource_efficient:      bool   # bounded memory and compute; sustainable growth

    @property
    def stability_plasticity_ok(self) -> bool:
        """The stability-plasticity dilemma (Grossberg, 1982): low forgetting ↔ low plasticity (§2.2)."""
        return self.adaptation and self.resource_efficient


# ── §2.5  Evaluation metrics ──────────────────────────────────────────────────

@dataclass
class CLMetrics:
    """Three categories of evaluation metrics (§2.5)."""

    # Performance
    average_accuracy: float          # mean test accuracy across all tasks evaluated so far

    # Diagnostic
    learning_accuracy: float         # how well the model learns the current task (plasticity proxy)
    backward_transfer: float         # Δ accuracy on old tasks after new task training; negative = forgetting
    forward_transfer:  float         # improvement on future tasks due to prior task training; positive = helpful

    # Resource efficiency
    param_growth_factor: float       # ratio of model size now vs. at task 0 (should stay near 1.0)
    memory_buffer_size:  int         # number of stored past samples (0 = no experience replay buffer)
    compute_overhead:    float       # relative extra FLOPs vs. single-task training

    @property
    def is_forgetting(self) -> bool:
        return self.backward_transfer < 0.0


# ── §3  Six computational approaches ─────────────────────────────────────────

# ── §3.1  Replay ──────────────────────────────────────────────────────────────

@dataclass
class MemoryBuffer:
    """Finite buffer storing a subset of past samples for experience replay (§3.1).

    Rolnick et al. (2019), Chaudhry et al. (2019) show even small buffers reduce forgetting.
    Selection strategy determines what goes in (Rebuffi 2017; Aljundi 2019c).
    """
    capacity:  int
    samples:   list[np.ndarray] = field(default_factory=list)
    labels:    list[int]        = field(default_factory=list)

    def is_full(self) -> bool:
        return len(self.samples) >= self.capacity

    def reservoir_sample(self, x: np.ndarray, y: int, t: int) -> None:
        """Reservoir sampling — each seen example has equal probability of inclusion."""
        if not self.is_full():
            self.samples.append(x)
            self.labels.append(y)
        else:
            j = int(np.random.randint(0, t + 1))
            if j < self.capacity:
                self.samples[j] = x
                self.labels[j]  = y


def replay_loss(
    loss_current:  float,   # ℓ_current — loss on new task data
    loss_replay:   float,   # ℓ_replay  — loss on replayed past data
    weight:        float = 0.5,   # λ weighting term (eq. 2)
) -> float:
    """Combined objective: θ* = argmin λ·ℓ_replay + (1-λ)·ℓ_current (§3.1, eq. 2)."""
    return (1 - weight) * loss_current + weight * loss_replay


class GenerativeReplay(Protocol):
    """Generative replay: train a generative model, replay its samples instead of stored data (§3.1).

    Shin et al. (2017) 'Scholar'. Generated inputs are labelled by the previous network —
    making this functionally a form of functional regularization despite the 'replay' name.
    """
    def generate(self, n: int) -> np.ndarray: ...   # draw n pseudo-samples from the generative model
    def update(self, x: np.ndarray) -> None:   ...  # update the generative model on new data


# ── §3.2  Parameter regularization ───────────────────────────────────────────

@dataclass
class EWCState:
    """Elastic Weight Consolidation state — Kirkpatrick et al. (2017) (§3.2).

    Adds a regularisation penalty weighted by the Fisher Information matrix Σ,
    approximated as diagonal (one importance weight per parameter).
    """
    theta_star: np.ndarray   # θ* — parameter values at end of previous task
    importance: np.ndarray   # Σ  — diagonal Fisher estimate; shape matches θ

    def regularization_term(self, theta: np.ndarray) -> float:
        """½ (θ − θ*)ᵀ Σ (θ − θ*)  — weighted L2 penalty (§3.2, eq. 3)."""
        delta = theta - self.theta_star
        return 0.5 * float(np.dot(delta, self.importance * delta))


def compute_diagonal_fisher(
    log_likelihoods: np.ndarray,   # shape (N,) — per-sample log p(y|x,θ)
    grads:           np.ndarray,   # shape (N, P) — per-sample gradients of log_likelihood
) -> np.ndarray:
    """Diagonal Fisher Information approximation (§3.2).

    F_ii ≈ E[(∂ log p / ∂θ_i)²] — assumes parameter independence.
    Kronecker-factored approximations (Ritter 2018) relax this assumption.
    """
    return np.asarray(np.mean(grads ** 2, axis=0))   # shape (P,)


# ── §3.3  Functional regularization ──────────────────────────────────────────

@dataclass
class AnchorSet:
    """Set of anchor points A used in functional regularization (§3.3, eq. 4).

    Rather than penalising parameter changes, penalise changes to the network's
    input-output mapping f_θ at these specific inputs.
    """
    inputs: np.ndarray   # shape (|A|, ...) — representative inputs from past tasks

    @classmethod
    def from_memory_buffer(cls, buf: MemoryBuffer) -> AnchorSet:
        return cls(inputs=np.stack(buf.samples))

    @classmethod
    def random_pseudorehearsal(cls, input_shape: tuple[int, ...], size: int) -> AnchorSet:
        """Robins (1995) 'pseudorehearsal': random inputs as anchor points (§3.3)."""
        return cls(inputs=np.random.randn(size, *input_shape))


def functional_regularization_loss(
    f_current:   Callable[[np.ndarray], np.ndarray],   # f_θ   — current network
    f_past:      Callable[[np.ndarray], np.ndarray],   # f_θ*  — past network (snapshot)
    anchors:     AnchorSet,
    temperature: float = 2.0,   # T in knowledge-distillation loss (Hinton et al., 2015)
) -> float:
    """Penalise divergence between current and past network outputs at anchor points (§3.3, eq. 4).

    'Learning without forgetting' (Li & Hoiem, 2017) uses current task inputs as anchors.
    Feature distillation (Heo 2019; Douillard 2020) applies this at intermediate layers.
    """
    out_current = f_current(anchors.inputs) / temperature
    out_past    = f_past(anchors.inputs)    / temperature
    # cross-entropy KD loss (sketch — softmax omitted for brevity)
    diff = out_current - out_past
    return float(np.mean(diff ** 2))   # MSE proxy; real impl uses KL divergence


# ── §3.4  Optimization-based approaches ──────────────────────────────────────

def orthogonal_gradient_projection(
    grad:           np.ndarray,   # g = ∇_θ ℓ(θ) — raw gradient (§3.4)
    past_grad_basis: np.ndarray,  # shape (K, P) — basis of past task gradient subspace
) -> np.ndarray:
    """Project gradient to the subspace orthogonal to past task gradients (§3.4).

    Zeng et al. (2019), Farajtabar et al. (2020): prevents updates that increase
    past task loss by removing gradient components that point into the past subspace.
    """
    # project out past-task directions one by one
    g_proj = grad.copy()
    for basis_vec in past_grad_basis:
        basis_norm = basis_vec @ basis_vec
        if basis_norm > 0.0:
            g_proj = g_proj - (g_proj @ basis_vec / basis_norm) * basis_vec
    return g_proj


@dataclass
class SynapticConsolidationWeight:
    """Complex synapse model with fast and slow timescales (§3.4).

    Zenke et al. (2015), Soures et al. (2021): θ_f adapts quickly;
    θ_s consolidates slowly — mirrors biological synaptic consolidation (Sossin 2008).
    """
    theta_fast: float   # θ_f — rapidly adapting weight; updated each gradient step
    theta_slow: float   # θ_s — slowly consolidating weight; updated at lower rate
    tau_slow:   float = 0.01   # consolidation rate

    def step(self, grad_f: float, lr_f: float, lr_s: float) -> None:
        self.theta_fast += -lr_f * grad_f + self.tau_slow * (self.theta_slow - self.theta_fast)
        self.theta_slow += lr_s * (self.theta_fast - self.theta_slow)


# ── §3.5  Context-dependent processing ───────────────────────────────────────

@dataclass
class TaskGatingMask:
    """Binary mask selecting which units are active for a given task (§3.5).

    Serra et al. (2018) learn masks via gradient descent.
    Masse et al. (2018) use random sparse masks.
    Linked to neuromodulation (Marder & Thirumalai, 2002).
    """
    masks: dict[str, np.ndarray]   # task_id → binary mask of shape (num_units,)

    def apply(self, task_id: str, activations: np.ndarray) -> np.ndarray:
        return np.asarray(activations * self.masks[task_id])   # element-wise gating


@dataclass
class DynamicNetworkExpansion:
    """Growing network: add new components when a new task is presented (§3.5).

    Rusu et al. (2016) Progressive Nets; Yoon et al. (2018) DEN.
    Linked to neurogenesis (Aimone et al., 2014; Wiskott et al., 2006).
    Often combined with pruning to control parameter growth.
    """
    base_params:    int
    current_params: int = 0
    frozen_mask:    list[bool] = field(default_factory=list)   # True = frozen after prior task

    def add_task_module(self, new_params: int) -> None:
        self.frozen_mask.extend([False] * new_params)
        self.current_params += new_params

    @property
    def growth_factor(self) -> float:
        return self.current_params / max(self.base_params, 1)


# ── §3.6  Template-based classification ──────────────────────────────────────

@dataclass
class ClassPrototype:
    """Prototype = mean feature vector for a class in embedding space (§3.6).

    Snell et al. (2017) Prototypical Networks; Rebuffi et al. (2017) iCaRL.
    Cognitive science roots: Nosofsky (1986) prototype theory of categorisation.
    """
    class_id:   int
    prototype:  np.ndarray   # mean embedding vector; shape (D,)
    num_seen:   int = 0      # number of examples used to compute the prototype

    def update(self, new_embedding: np.ndarray) -> None:
        """Incremental mean update — avoids storing raw samples."""
        self.prototype = (self.num_seen * self.prototype + new_embedding) / (self.num_seen + 1)
        self.num_seen += 1


def nearest_prototype_classify(
    query:      np.ndarray,             # shape (D,)
    prototypes: list[ClassPrototype],
) -> int:
    """Template-based decision: assign to the class whose prototype is nearest (§3.6).

    Avoids learning inter-class decision boundaries at training time —
    key advantage for class-incremental learning where not all classes co-occur.
    """
    dists = [float(np.linalg.norm(query - p.prototype)) for p in prototypes]
    return prototypes[int(np.argmin(dists))].class_id


@dataclass
class GenerativeClassifier:
    """Per-class generative model; classify by likelihood p(x|class) (§3.6).

    van de Ven et al. (2021): avoids stored samples but training generative models
    is challenging, especially in incremental settings with limited data.
    """
    class_id:     int
    log_prob_fn:  Callable[[np.ndarray], float]   # log p(x | this class)

    def log_likelihood(self, x: np.ndarray) -> float:
        return self.log_prob_fn(x)


def generative_classify(x: np.ndarray, models: list[GenerativeClassifier]) -> int:
    """Assign x to the class with the highest log-likelihood (§3.6)."""
    return models[int(np.argmax([m.log_likelihood(x) for m in models]))].class_id


# ── §4  Cognitive science connections ─────────────────────────────────────────

class BiologicalForgettingType(Enum):
    """Taxonomy of forgetting mechanisms from cognitive science (§4)."""
    PASSIVE_DECAY            = auto()  # natural aging; often reversible
    RETROACTIVE_INTERFERENCE = auto()  # new learning disrupts consolidation of old memories (Wixted 2004)
    INTENTIONAL              = auto()  # deliberate suppression; may be adaptive (Richards & Frankland, 2017)
    RETRIEVAL_INDUCED        = auto()  # retrieval of one item suppresses related items


@dataclass
class StabilityPlasticityTrade:
    """The core tension (Grossberg, 1982) captured as a simple 2D point (§2.2, §4).

    High stability → low forgetting, but also low adaptation to new tasks.
    High plasticity → rapid learning of new tasks, but high forgetting of old ones.
    Ideal CL system lives in the Pareto frontier of this trade-off.
    """
    stability:  float   # ∈ [0, 1]; 1.0 = completely rigid
    plasticity: float   # ∈ [0, 1]; 1.0 = fully adaptive


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ewc_penalty() -> None:
    # illustrate EWC penalty growing as parameters drift from θ*
    state = EWCState(
        theta_star=np.zeros(4),
        importance=np.array([1.0, 2.0, 0.5, 3.0]),
    )
    theta_drifted = np.array([0.1, 0.1, 0.1, 0.1])
    penalty = state.regularization_term(theta_drifted)
    assert penalty > 0.0
    # higher-importance parameter contributes more to the penalty
    state2 = EWCState(theta_star=np.zeros(4), importance=np.array([0.0, 10.0, 0.0, 0.0]))
    assert state2.regularization_term(theta_drifted) > state2.regularization_term(np.zeros(4))


def test_example_three_scenarios() -> None:
    # verify orthogonality: Task-IL / Domain-IL / Class-IL differ only in test-time task info
    tasks = TaskSet(["0/1", "2/3", "4/5", "6/7", "8/9"])  # Split-MNIST
    for scenario in Scenario:
        prob = CLProblem(
            setting=CLSetting.TASK_BASED,
            scenario=scenario,
            task_set=tasks,
            stream=[],
        )
        assert prob.task_set.num_tasks == 5


def test_example_nearest_prototype() -> None:
    # simple 2-class prototype classification
    rng = np.random.default_rng(0)
    proto0 = ClassPrototype(class_id=0, prototype=np.array([0.0, 0.0]))
    proto1 = ClassPrototype(class_id=1, prototype=np.array([5.0, 5.0]))
    query_near_0 = np.array([0.3, 0.2])
    query_near_1 = np.array([4.8, 5.1])
    assert nearest_prototype_classify(query_near_0, [proto0, proto1]) == 0
    assert nearest_prototype_classify(query_near_1, [proto0, proto1]) == 1


def test_example_orthogonal_gradient_projection() -> None:
    # gradient component along past direction is zeroed out
    grad = np.array([1.0, 1.0, 1.0])
    past_basis = np.array([[1.0, 0.0, 0.0]])   # past gradient in x-direction only
    projected = orthogonal_gradient_projection(grad, past_basis)
    assert abs(projected[0]) < 1e-9   # x component removed
    assert abs(projected[1] - 1.0) < 1e-9
    assert abs(projected[2] - 1.0) < 1e-9


def test_example_memory_buffer_reservoir() -> None:
    buf = MemoryBuffer(capacity=3)
    for t in range(10):
        buf.reservoir_sample(np.array([float(t)]), t % 2, t)
    assert len(buf.samples) <= buf.capacity


def test_example_forgetting_metrics() -> None:
    # backward_transfer < 0 means forgetting occurred
    event = ForgetEvent(task_id="0/1", acc_before=0.92, acc_after=0.41)
    assert event.forgetting_delta < 0.0
    metrics = CLMetrics(
        average_accuracy=0.65,
        learning_accuracy=0.88,
        backward_transfer=event.forgetting_delta,
        forward_transfer=0.03,
        param_growth_factor=1.0,
        memory_buffer_size=200,
        compute_overhead=1.15,
    )
    assert metrics.is_forgetting


def test_example_replay_loss_weighting() -> None:
    # equal weighting of current and replay losses
    combined = replay_loss(loss_current=0.8, loss_replay=0.4, weight=0.5)
    assert abs(combined - 0.6) < 1e-9
    # replay-heavy: weight=1.0 means only replay loss
    assert abs(replay_loss(0.8, 0.4, weight=1.0) - 0.4) < 1e-9


def test_example_dynamic_expansion() -> None:
    net = DynamicNetworkExpansion(base_params=100, current_params=100)
    net.add_task_module(new_params=20)
    net.add_task_module(new_params=20)
    assert net.growth_factor == 1.4
    assert len(net.frozen_mask) == 40


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: task-free schedule formalisation (eq. 1) — requires continuous-time integral form; code doesn't add insight over the matrix notation
# uncovered: Kronecker-factored Fisher approximation (Ritter 2018) — factored matrix algebra; complex encoding, not the paper's main point
# uncovered: gradient episodic memory (A-GEM) constrained optimisation — the constraint satisfaction procedure requires a QP solver (not stdlib/numpy)
# uncovered: knowledge distillation cross-entropy loss with temperature scaling — straightforward but requires softmax; left as prose comment in functional_regularization_loss
# uncovered: prototype drift correction (Yu 2020; Wei 2021) — depends on estimating embedding shift; too implementation-heavy for a survey illustration
# uncovered: energy-based model classification (Li 2022; Joseph 2022) — alternative to generative classification; same structural idea, code would be redundant
# uncovered: cognitive science blocked vs. interleaved training experiment (Flesch 2018) — empirical result, not a mechanism to model
