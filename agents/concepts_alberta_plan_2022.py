"""
Sutton, Bowling & Pilarski (2022/2023) — "The Alberta Plan for AI Research"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

# ── Agent–environment interface ───────────────────────────────────────────────

# Paper: "An agent and an environment exchange signals on a fine time scale." (§Research Vision)
# Three time series constitute the agent's complete experience:

Observation = list[float]  # paper: o_t — partial view of environment; not expected to be Markov (footnote 2)
Action      = int           # paper: a_t — sent to environment each step
Reward      = float         # paper: r_t — scalar; "defines the ultimate goal of the agent" (§Research Vision)

@dataclass
class Experience:
    observation: Observation
    action:      Action
    reward:      Reward
    t:           int   # paper: discrete time index; all three signals indexed uniformly


# ── Base agent — four components ──────────────────────────────────────────────

# Paper §Designing around a base agent: four primary internal components, all learnable,
# all connected by the state signal produced by Perception.

State = list[float]   # paper: "agent's summary of its past experience" (§Designing around a base agent)

@dataclass
class BaseAgent:
    # Each callable below is one of the four architectural components (Figure 2).
    perception:      Callable[[Observation, State], State]         # paper: Perception — updates state from new observation; runs every step (foreground)
    primary_policy:  Callable[[State], Action]                     # paper: primary reactive policy — selects action; runs every step (foreground)
    value_functions: list[Callable[[State], float]]                # paper: set of value functions, one per policy; updated every step (foreground)
    transition_model: Callable[[State, Action], tuple[State, float]]  # paper: transition model — predicts (next_state, reward); used by planning (foreground + background)

    state: State = field(default_factory=list)

    def step(self, obs: Observation, reward: Reward) -> Action:
        # Paper: "temporal uniformity — all times are the same with respect to the algorithms" (§Research Vision)
        # All four components operate on every time step; planning runs asynchronously in the background.
        self.state = self.perception(obs, self.state)             # foreground: state construction
        action     = self.primary_policy(self.state)              # foreground: reactive action selection
        _          = [vf(self.state) for vf in self.value_functions]  # foreground: value function evaluation
        # planning happens here asynchronously, in background; uses transition_model
        # paper: "planning would typically not be complete in a single time step" (§Designing around a base agent)
        return action


# ── Generalized Value Function (GVF) ─────────────────────────────────────────

# Paper: "GVFs are a generalization of value functions to estimate temporally extended
# expected sums of a wide range of non-reward signals of interest." (footnote 12, §Step 3)

class GVF(NamedTuple):
    cumulant:    Callable[[Experience], float]   # paper: c_t — the quantity being predicted; can be any signal, not just reward
    discount:    Callable[[Experience], float]   # paper: γ — continuation probability at each step
    termination: Callable[[Experience], bool]    # paper: β — whether the GVF question ends here
    policy:      Callable[[State], Action]       # paper: π — the behaviour policy whose predictions are being made

# Standard reward-maximizing value function is the degenerate GVF where
# cumulant = reward, discount = constant γ, termination = never (continuing task).


# ── Option — temporally abstract action ───────────────────────────────────────

# Paper: "a policy together with a termination condition" (§Designing around a base agent)
# Options let planning operate at a coarser timescale than the primitive action step.

class Option(NamedTuple):
    initiation:  Callable[[State], bool]    # paper: I — set of states in which option may be invoked
    policy:      Callable[[State], Action]  # paper: π_o — intra-option policy
    termination: Callable[[State], float]   # paper: β — probability of terminating in each state


# ── Reward-respecting subtask ─────────────────────────────────────────────────

# Paper §Step 10: "highest ranked features are made each into a separate reward-respecting
# subtask with a terminal value that encourages ending when the feature is high." (STOMP)
# The same feature f(s) serves as both the cumulant signal and the terminal value.

@dataclass
class Subtask:
    feature_fn:     Callable[[State], float]   # paper: f — the state feature; high value = goal attained
    feature_name:   str                        # human label for ranking and auditing

    def terminal_value(self, state: State) -> float:
        return self.feature_fn(state)          # paper: "terminal value proportional to the feature" (§Step 10)

    def as_gvf(self, policy: Callable[[State], Action]) -> GVF:
        # Subtask induces a GVF where the cumulant is the feature and γ decays to termination.
        return GVF(
            cumulant    = lambda exp: self.feature_fn(exp.observation),
            discount    = lambda exp: 0.99,
            termination = lambda exp: self.feature_fn(exp.observation) > 0.9,  # crude threshold
            policy      = policy,
        )


# ── STOMP element — the progression unit ─────────────────────────────────────

# Paper §Step 10: "SubTask → Option → Model → Planning" — each feature spawns this 4-part
# structure, driving temporally abstract cognitive development (Figure 3).

TransitionModelFn = Callable[[State, Option], tuple[State, float]]  # predicts (terminal_state, cumulative_reward)

@dataclass
class STOMPElement:
    feature:      Callable[[State], float]   # paper: state feature f that defines the subtask (STOMP S)
    subtask:      Subtask                    # paper: reward-respecting subtask attaining the feature (STOMP T)
    option:       Option                     # paper: learned policy for the subtask (STOMP O)
    option_model: TransitionModelFn          # paper: learned transition model for the option (STOMP M)
    utility:      float = 0.0               # paper: Oak adds a utility score; low-utility elements are replaced (§Step 11)


# ── Oak — continual element lifecycle ─────────────────────────────────────────

# Paper §Step 11: "feedback processes that continually assess the utility of all elements
# (features, subtasks, options, and option models) and determine which should be removed
# and replaced with new elements."

@dataclass
class OakRegistry:
    elements: list[STOMPElement] = field(default_factory=list)
    capacity: int = 16   # paper: resource budget for how many elements exist at once (§Step 2)

    def update_utility(self, element: STOMPElement, utility: float) -> None:
        element.utility = utility   # paper: utility assessed from usefulness in learning and planning processes (§Step 11)

    def maybe_replace(self, new_element: STOMPElement) -> STOMPElement | None:
        # paper: "if an option model is never useful in planning … delete and replace" (§Step 11)
        if len(self.elements) < self.capacity:
            self.elements.append(new_element)
            return None
        worst = min(self.elements, key=lambda e: e.utility)
        if new_element.utility > worst.utility:
            self.elements.remove(worst)
            self.elements.append(new_element)
            return worst                # returns the evicted element
        return None

    def ranked_features(self) -> list[STOMPElement]:
        return sorted(self.elements, key=lambda e: e.utility, reverse=True)


# ── Option keyboard ───────────────────────────────────────────────────────────

# Paper §Step 11: "options can be referenced by a real-valued vector with one component
# for each subtask … a keyboard vector with multiple nonzero components — a chord —
# references an option based on the combination of the component options." (Barreto et al. 2019)

KeyboardVector = list[float]   # paper: one component per subtask; 1.0 = play that key, 0.0 = silent

@dataclass
class OptionKeyboard:
    keys: list[STOMPElement]   # paper: each key maps to one subtask/option pair

    def chord_terminal_value(self, state: State, vector: KeyboardVector) -> float:
        # Design 2 from §Step 11: "subtask that uses rewards and receives terminal value
        # proportional to all nonzero components of the keyboard vector"
        assert len(vector) == len(self.keys)
        return sum(
            weight * key.subtask.terminal_value(state)
            for key, weight in zip(self.keys, vector)
            if weight > 0.0
        )

    def is_chord(self, vector: KeyboardVector) -> bool:
        return sum(1 for w in vector if w > 0.0) > 1   # paper: chord = multiple nonzero keys simultaneously


# ── Step 1: Continual linear learner with per-weight step-sizes ───────────────

# Paper §Step 1, eqs. (1) and (2):
#   w_{t+1}^i = w_t^i + α_t^i · (y_t* − y_t) · x̃_t^i    for all i   (eq. 1)
#   b_{t+1}   = b_t   + α_t^b · (y_t* − b_t)               (eq. 2)

@dataclass
class RunningStats:
    mean: float = 0.0
    var:  float = 1.0
    n:    int   = 0

    def update(self, x: float) -> None:
        # Online Welford update; paper: "non-stationary (tracking) estimates of µ and σ" (§Step 1)
        self.n   += 1
        delta     = x - self.mean
        self.mean += delta / self.n
        self.var  += (delta * (x - self.mean) - self.var) / self.n

    def normalize(self, x: float) -> float:
        # paper: x̃_t^i = (x_t^i − µ_t^i) / σ_t^i (§Step 1)
        std = math.sqrt(max(self.var, 1e-8))
        return (x - self.mean) / std


@dataclass
class ContinualLinearLearner:
    # paper: "an affine mapping w_t^T x_t + b_t that closely approximates y_t*" (§Step 1)
    weights:     list[float]
    bias:        float       = 0.0
    step_sizes:  list[float] = field(default_factory=list)   # paper: α_t^i — per-feature, meta-learned (§Step 1)
    step_size_b: float       = 0.01                          # paper: α_t^b — step-size for the bias term (eq. 2)
    stats:       list[RunningStats] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.weights)
        if not self.step_sizes:
            self.step_sizes = [0.01] * n    # paper: step-sizes should be meta-learned, not hand-set (§Step 1)
        if not self.stats:
            self.stats = [RunningStats() for _ in range(n)]

    def predict(self, x: list[float]) -> float:
        # paper: y_t = w_t^T x̃_t + b_t (§Step 1)
        x_norm = [s.normalize(xi) for s, xi in zip(self.stats, x)]
        return sum(w * xn for w, xn in zip(self.weights, x_norm)) + self.bias

    def update(self, x: list[float], y_star: float) -> None:
        # eq. (1): w_{t+1}^i = w_t^i + α_t^i · (y* − y) · x̃_t^i
        # eq. (2): b_{t+1}   = b_t   + α_t^b · (y* − b_t)
        for s, xi in zip(self.stats, x):
            s.update(xi)
        y = self.predict(x)
        error = y_star - y
        x_norm = [s.normalize(xi) for s, xi in zip(self.stats, x)]
        for i, (w, alpha, xn) in enumerate(zip(self.weights, self.step_sizes, x_norm)):
            self.weights[i] = w + alpha * error * xn   # eq. (1)
        self.bias += self.step_size_b * (y_star - self.bias)   # eq. (2)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_learner_reduces_error() -> None:
    # §Step 1: learner reduces squared error over a stationary target
    # constant input → x_norm = 0 (zero variance); bias absorbs all prediction; step_size_b=0.1 converges in ~200 steps
    learner = ContinualLinearLearner(weights=[0.0, 0.0], step_size_b=0.1)
    for _ in range(200):
        learner.update([1.0, 2.0], y_star=5.0)
    assert abs(learner.predict([1.0, 2.0]) - 5.0) < 0.01


def test_example_normalization_tracks_mean() -> None:
    # §Step 1: RunningStats online normalization; normalized mean converges toward zero
    s = RunningStats()
    for v in [10.0, 20.0, 30.0, 40.0, 50.0]:
        s.update(v)
    assert abs(s.normalize(30.0)) < 0.1   # 30.0 is the mean → normalized ≈ 0


def test_example_gvf_cumulant_is_not_reward() -> None:
    # §Step 3: GVF cumulant can be any signal; here we track a non-reward observation component
    gvf = GVF(
        cumulant    = lambda exp: exp.observation[0],   # predict first sensor channel
        discount    = lambda exp: 0.9,
        termination = lambda exp: False,
        policy      = lambda state: 0,
    )
    exp = Experience(observation=[3.14, 0.0], action=0, reward=1.0, t=0)
    assert gvf.cumulant(exp) == 3.14
    assert gvf.discount(exp) == 0.9


def test_example_subtask_terminal_value() -> None:
    # §Step 10 (STOMP): feature value IS the terminal value — reward-respecting subtask
    subtask = Subtask(feature_fn=lambda s: s[0], feature_name="feature_0")
    assert subtask.terminal_value([0.8, 0.2]) == 0.8


def test_example_oak_evicts_lowest_utility() -> None:
    # §Step 11: Oak replaces the lowest-utility element when at capacity
    oak = OakRegistry(capacity=2)
    e1 = STOMPElement(feature=lambda s: s[0], subtask=Subtask(lambda s: s[0], "f0"),
                      option=Option(lambda s: True, lambda s: 0, lambda s: 0.0),
                      option_model=lambda s, o: (s, 0.0), utility=0.1)
    e2 = STOMPElement(feature=lambda s: s[1], subtask=Subtask(lambda s: s[1], "f1"),
                      option=Option(lambda s: True, lambda s: 0, lambda s: 0.0),
                      option_model=lambda s, o: (s, 0.0), utility=0.9)
    oak.maybe_replace(e1)
    oak.maybe_replace(e2)
    assert len(oak.elements) == 2
    e3 = STOMPElement(feature=lambda s: s[2], subtask=Subtask(lambda s: s[2], "f2"),
                      option=Option(lambda s: True, lambda s: 0, lambda s: 0.0),
                      option_model=lambda s, o: (s, 0.0), utility=0.5)
    evicted = oak.maybe_replace(e3)
    assert evicted is e1                    # lowest-utility element (0.1) was evicted
    assert e2 in oak.elements              # high-utility element retained


def test_example_keyboard_chord_detection() -> None:
    # §Step 11: a keyboard vector with more than one nonzero component is a chord
    e  = STOMPElement(feature=lambda s: 0.0, subtask=Subtask(lambda s: 0.0, "x"),
                      option=Option(lambda s: True, lambda s: 0, lambda s: 0.0),
                      option_model=lambda s, o: (s, 0.0))
    kb = OptionKeyboard(keys=[e, e, e])
    assert not kb.is_chord([1.0, 0.0, 0.0])   # single key
    assert kb.is_chord([1.0, 0.5, 0.0])       # two nonzero keys = chord


def test_example_temporal_uniformity_runs_all_components() -> None:
    # §Research Vision: every component runs on every time step — temporal uniformity
    calls: list[str] = []

    def perception(obs: Observation, s: State) -> State:
        calls.append("perception"); return [0.0]

    def policy(s: State) -> Action:
        calls.append("policy"); return 0

    def vf(s: State) -> float:
        calls.append("vf"); return 0.0

    agent = BaseAgent(
        perception       = perception,
        primary_policy   = policy,
        value_functions  = [vf],
        transition_model = lambda s, a: ([0.0], 0.0),
    )
    agent.step([1.0], reward=0.0)
    assert "perception" in calls
    assert "policy"     in calls
    assert "vf"         in calls


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: meta-learning of per-weight step-sizes (§Step 1) — algorithms cited from Sutton 1992, Mahmood et al. 2012; not defined in this paper
# uncovered: feature generation and replacement heuristics (§Step 2) — "smart generation" left for future work
# uncovered: off-policy GVF learning (§Step 3) — references GTD/Emphatic TD; not defined here
# uncovered: average-reward RL (§Steps 5–7) — references existing formalism; no new equations
# uncovered: asynchronous/prioritized planning algorithms (§Steps 7–9) — referenced to Moore & Atkeson, Van Seijen; not defined
# uncovered: option discovery from feature ranking (§Step 10) — process described in words; no concrete algorithm
# uncovered: exo-cerebellum / exo-cortex IA agent (§Step 12) — vision sketch only; no specification
# uncovered: Intelligence Amplification (IA) theory — cited to Ashby 1956, Licklider 1960; not formalized here
# uncovered: the "bitter lesson" / scaling argument — philosophical position, not an algorithm (footnote 3)
