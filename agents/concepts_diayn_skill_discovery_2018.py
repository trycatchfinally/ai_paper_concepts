"""
Eysenbach et al. (2018) — "Diversity is All You Need: Learning Skills Without a Reward Function"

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

import numpy as np

# ── Core Concepts ──────────────────────────────────────────────────────────────

# A "skill" (paper §3.1) is a latent-conditioned policy: π(a | s, z).
# z is the skill index, sampled once per episode from a fixed uniform prior p(z).
# The skill is fixed for the entire episode — only z changes between episodes.

@dataclass
class Skill:
    index: int           # paper: z — the categorical skill label
    num_skills: int      # paper: N — total number of skills in the repertoire

    def prior_log_prob(self) -> float:
        # paper: log p(z) = log(1/N) — uniform prior, fixed throughout training (§3.2)
        # Fixing p(z) (rather than learning it) prevents the "Matthew Effect" collapse (§4.1 Q4)
        return -math.log(self.num_skills)


# ── Information-Theoretic Objective ───────────────────────────────────────────

# DIAYN maximises (Eq. 1, §3.1):
#   F(θ) = I(S; Z) + H[A | S] − I(A; Z | S)
#
# Rearranged (Eq. 2):
#   F(θ) = H[Z] − H[Z | S] + H[A | S, Z]
#
# Interpretation of the three terms:
#   H[Z]       — prior over skills has high entropy (guaranteed by fixing p(z) uniform)
#   −H[Z | S]  — skill z is easy to infer from the current state s  (discriminability)
#   H[A | S, Z]— each skill acts as randomly as possible  (diversity via max-entropy policy)

def information_theoretic_objective(
    entropy_prior: float,        # H[Z] — constant for uniform prior: log(N)
    entropy_skill_given_state: float,  # H[Z | S] — should be minimised (→ 0 at optimum)
    entropy_action_given_state_skill: float,  # H[A | S, Z] — maximised by SAC's entropy term
) -> float:
    # paper: Eq. 2 — the full DIAYN objective
    return entropy_prior - entropy_skill_given_state + entropy_action_given_state_skill


# ── Variational Lower Bound ────────────────────────────────────────────────────

# We cannot compute p(z | s) exactly (requires marginalising over all trajectories).
# A learned discriminator q_φ(z | s) approximates it.
# Jensen's Inequality gives a variational lower bound G(θ, φ) ≤ F(θ)  (§3.1).

def variational_lower_bound(
    log_q_z_given_s: float,   # log q_φ(z | s) — discriminator output for the true skill
    log_p_z: float,           # log p(z) — baseline; −log(N) for uniform prior
    action_entropy: float,    # H[A | S, Z] — handled by SAC's entropy regularisation
) -> float:
    # paper: G(θ, φ) = H[A | S, Z] + E[log q_φ(z | s) − log p(z)]  (§3.1)
    return action_entropy + log_q_z_given_s - log_p_z


# ── Pseudo-Reward ──────────────────────────────────────────────────────────────

# The task reward is replaced entirely by an intrinsic pseudo-reward derived from
# the discriminator.  No external reward signal is used during unsupervised training.

def pseudo_reward(
    log_q_z_given_s: float,   # log q_φ(z | s) — how confident the discriminator is
    log_p_z: float,           # log p(z) — baseline subtracted to keep reward non-negative
) -> float:
    # paper: r_z(s, a) = log q_φ(z | s) − log p(z)  (Eq. 3, §3.2)
    # The log p(z) baseline:
    #   1. Ensures reward ≥ 0 when discriminator beats chance (Appendix A)
    #   2. Discourages the agent from ending the episode early (Appendix A)
    return log_q_z_given_s - log_p_z


# ── Discriminator ─────────────────────────────────────────────────────────────

# The discriminator q_φ(z | s) is a classifier that predicts which skill produced
# a given state.  It is trained with cross-entropy on (state, skill) pairs.
# Crucially it operates on individual states, not full trajectories (§3.1, §4.1 Q4):
#   — provides denser reward signal than trajectory-level discriminators
#   — allows overlapping trajectories as long as states eventually diverge (§4.1 Q3)

@dataclass
class Discriminator:
    num_skills: int
    # In practice: a neural network with softmax output.
    # Here represented as a callable for type clarity.
    _net: Callable[[np.ndarray], np.ndarray] = field(repr=False,
        default_factory=lambda: lambda s: np.ones(1) / 1)  # placeholder

    def log_prob(self, state: np.ndarray, skill_index: int) -> float:
        # Returns log q_φ(z=skill_index | state)
        logits = self._net(state)                    # shape: (num_skills,)
        log_probs = logits - np.log(np.sum(np.exp(logits)))  # log-softmax
        return float(log_probs[skill_index])


# ── DIAYN Algorithm (Algorithm 1) ─────────────────────────────────────────────

# The algorithm alternates two cooperative updates (§3.2, §3.3):
#   1. Skill policy π_θ(a | s, z):  trained with SAC using the pseudo-reward r_z(s, a)
#   2. Discriminator q_φ(z | s):    trained with SGD to classify states by skill
#
# "Cooperative" distinguishes DIAYN from adversarial formulations (§3.3):
# both parties improve at the same objective, avoiding saddle-point instabilities.

class Transition(NamedTuple):
    state: np.ndarray
    action: np.ndarray
    next_state: np.ndarray
    skill: int               # paper: z — fixed for the episode

@dataclass
class DIAYNTrainer:
    num_skills: int          # paper: N — cardinality of the categorical skill space
    entropy_alpha: float     # paper: α = 0.1  (SAC entropy temperature, §3.2, App. C)
    steps_per_episode: int   # paper: T — episode length before resetting

    def sample_skill(self, rng: np.random.Generator) -> int:
        # paper: z ~ p(z) — uniform categorical, sampled once per episode (Algorithm 1)
        return int(rng.integers(self.num_skills))

    def compute_reward(self, discriminator: Discriminator, t: Transition) -> float:
        # paper: r_z(s, a) = log q_φ(z | s_{t+1}) − log p(z)  (Algorithm 1, §3.2)
        # Note: reward is computed on *next* state (s_{t+1}), not current state.
        log_q = discriminator.log_prob(t.next_state, t.skill)
        log_p = -math.log(self.num_skills)
        return log_q - log_p

    # SAC policy update and discriminator SGD update are standard deep RL steps;
    # they are stubbed here because the RL infrastructure is not the paper's contribution.
    def update_policy(self, transitions: list[Transition]) -> None: ...
    def update_discriminator(self, transitions: list[Transition]) -> None: ...


# ── Fixed vs. Learned Prior p(z) ──────────────────────────────────────────────

# A central design choice (§4.1 Q4, Appendix E):
#   DIAYN:  p(z) is fixed uniform  →  all skills receive training signal throughout
#   VIC:    p(z) is learned        →  collapses to a handful of skills ("Matthew Effect")
#
# Effective number of skills = exp(H[Z]).  Fixed uniform → exp(log N) = N.
# Learned p(z) rapidly drops to exp(H) << N as the prior concentrates (Fig. 17).

def effective_num_skills(skill_log_probs: np.ndarray) -> float:
    # paper: effective num. skills = exp(H[Z])  (Appendix E.2)
    # For uniform p(z) over N skills this equals N exactly.
    entropy = -float(np.sum(np.exp(skill_log_probs) * skill_log_probs))
    return math.exp(entropy)


# ── Gridworld Optimum ─────────────────────────────────────────────────────────

# For a gridworld the unique optimum is an even partition of states among skills,
# each skill having a uniform stationary distribution over its partition (Appendix B).
# This gives H[Z | S] = 0 (perfectly discriminable) and H[Z] = log(N) (maximum).
#
# The entropy regulariser (H[A | S, Z]) creates a boundary effect: skills prefer
# partitions with *short borders*, because border states force a discriminability-
# diversity tradeoff (Fig. 11, Lemma B.2: objective within O(1/N) of optimum).

@dataclass
class GridworldSkillPartition:
    grid_size: int        # paper: N — side length of the N×N gridworld
    num_skills: int       # paper: K — number of skills to partition into

    def partition_entropy_gain(self) -> float:
        # paper: Lemma B.1 — un-regularised DIAYN objective at optimum = log(K)
        # (H[Z] = log K, H[Z|S] = 0 when states partition perfectly)
        return math.log(self.num_skills)

    def boundary_penalty(self) -> float:
        # paper: Lemma B.2 — entropy regulariser loses log(4) / (2N) at boundary states
        # "distance" from optimum goes to 0 as the grid grows
        return math.log(4) / (2 * self.grid_size)


# ── Downstream Applications ───────────────────────────────────────────────────

# Skills discovered without reward can be applied three ways (§4.2):

# 1. Policy Initialisation (§4.2.1)
#    Select the skill with the highest task reward, fine-tune with task reward.
#    Both actor and critic weights are initialised from the pre-trained skill.

def select_best_skill(task_rewards: list[float]) -> int:
    # paper: choose skill z* = argmax_z E[r_task | z]  (§4.2.1)
    return int(np.argmax(task_rewards))


# 2. Hierarchical RL (§4.2.2)
#    A meta-controller chooses which skill to execute for the next k steps.
#    The meta-controller has the same observation space as the primitive skills.

@dataclass
class MetaController:
    num_skills: int
    horizon_steps: int   # paper: k — steps per skill in the hierarchy (k=100 ant, k=10 cheetah)

    def select_skill(self, state: np.ndarray) -> int:
        # paper: meta-controller action ∈ {0, …, N−1}  (§4.2.2)
        # In practice: another neural network trained with task reward.
        return 0  # stub


# 3. Imitation Learning via M-projection (§4.2.3, Appendix G)
#    Given expert trajectory τ* = {s_i}, find the skill most likely to reproduce it.
#    This is an M-projection onto the family of skill-induced state distributions.

def imitate_expert(
    discriminator: Discriminator,
    expert_states: list[np.ndarray],  # paper: τ* = {(s_i)}
) -> int:
    # paper: ẑ = argmax_z Π_{s∈τ*} q_φ(z | s)  (§4.2.3)
    # Equivalent to argmax_z Σ log q_φ(z | s)  (log-sum for numerical stability)
    # M-projection: minimises D(p* || p_z), ensuring retrieved skill visits all expert states
    num_skills = discriminator.num_skills
    log_probs = np.zeros(num_skills)
    for state in expert_states:
        for z in range(num_skills):
            log_probs[z] += discriminator.log_prob(state, z)
    return int(np.argmax(log_probs))


# ── Discriminator-Conditioned Subset Observation (Prior Injection) ─────────────

# When domain knowledge is available, the discriminator can be conditioned on a
# subset f(s) of the state rather than the full observation (§4.1 Q7):
#   E[log q_φ(z | f(s))]
# For ant navigation, f(s) = centre-of-mass position → skills learn to move COM.
# This is the only supervision mechanism; the pseudo-reward remains unsupervised.

ObservationProjection = Callable[[np.ndarray], np.ndarray]

def build_com_projection(com_indices: list[int]) -> ObservationProjection:
    # paper: f(s) — project full state to centre-of-mass coordinates  (§4.1 Q7)
    def project(state: np.ndarray) -> np.ndarray:
        return state[com_indices]
    return project


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_pseudo_reward_nonnegative() -> None:
    # When the discriminator is better than chance, reward should be ≥ 0.
    # chance level: log q = log(1/N)  →  reward = log(1/N) − log(1/N) = 0
    num_skills = 10
    log_p = -math.log(num_skills)
    # at chance
    r_chance = pseudo_reward(log_p, log_p)
    assert abs(r_chance) < 1e-9
    # better than chance
    r_better = pseudo_reward(math.log(0.5), log_p)
    assert r_better > 0

def test_example_effective_skills_uniform() -> None:
    # For a uniform distribution over N skills, effective num skills == N.
    N = 20
    log_probs = np.full(N, -math.log(N))
    result = effective_num_skills(log_probs)
    assert abs(result - N) < 1e-6

def test_example_imitation_selects_matching_skill() -> None:
    # If only skill 2 assigns high probability to the expert states, it is selected.
    num_skills = 5
    # Fake discriminator: returns uniform except skill 2 gets most mass on state=[1,0]
    def fake_net(state: np.ndarray) -> np.ndarray:
        logits = np.zeros(num_skills)
        if state[0] > 0.5:
            logits[2] = 10.0   # skill 2 strongly preferred
        return logits
    disc = Discriminator(num_skills=num_skills, _net=fake_net)
    expert = [np.array([1.0, 0.0])] * 5
    selected = imitate_expert(disc, expert)
    assert selected == 2

def test_example_gridworld_boundary_penalty_shrinks() -> None:
    # As the gridworld grows, the boundary penalty O(1/N) shrinks to zero.
    small = GridworldSkillPartition(grid_size=4, num_skills=2).boundary_penalty()
    large = GridworldSkillPartition(grid_size=100, num_skills=2).boundary_penalty()
    assert large < small

def test_example_skill_prior_log_prob() -> None:
    # Uniform prior: log p(z) = −log(N) for all z.
    s = Skill(index=3, num_skills=10)
    assert abs(s.prior_log_prob() - (-math.log(10))) < 1e-9

def test_example_select_best_skill() -> None:
    rewards = [10.0, 50.0, 30.0, 5.0]
    assert select_best_skill(rewards) == 1

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SAC (Soft Actor-Critic) implementation — standard RL infrastructure, not the paper's contribution
# uncovered: neural network architecture details — 300-unit MLPs, concatenated skill index (App. C)
# uncovered: convergence proof for the continuous/approximate setting — not provided by the authors; code would not add insight
# uncovered: VIC learned-prior update rule (Appendix E.1) — Lagrange-multiplier derivation is mathematical; the conclusion (collapse) is captured by effective_num_skills
# uncovered: imitation learning quantitative evaluation (Appendix G) — benchmark logistics, not algorithmic
# uncovered: environment wrappers (HalfCheetah, Ant, Hopper) — standard OpenAI Gym, not paper contribution
