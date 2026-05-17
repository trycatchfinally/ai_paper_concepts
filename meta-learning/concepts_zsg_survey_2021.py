"""
Kirk, Zhang, Grefenstette, Rocktäschel (2021/2023) — "A Survey of Zero-shot Generalisation in Deep Reinforcement Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable
import numpy as np


# ── Core motivation ───────────────────────────────────────────────────────────
# §1: standard RL benchmarks (Atari, MuJoCo) evaluate on the same environment
# the agent trained on. Real-world deployment requires zero-shot generalisation
# to novel, unseen environment instances.
# ZSG (Zero-Shot Generalisation): no additional training on test environments.
# Contrast with domain adaptation and meta-RL — those allow test-time interaction.
# Key claim: ZSG is a *class* of problems, not a single problem; the No Free
# Lunch theorem implies improving one sub-problem may harm another.


# ── Contextual MDP (CMDP) — the foundational formalism ───────────────────────
# §3: extends POMDP with a context variable c ∈ C that:
# (a) determines the specific MDP (transition function, reward, initial state dist.)
# (b) does not change within an episode (only between episodes)
# (c) may or may not be observable to the policy
#
# A specific context c* gives a "context-MDP" M_{c*} — one level, task, or instance.
# The context plays the role of the random seed / parameter vector / task ID.

@dataclass
class CMDP:
    """
    §3 Definition 1: Contextual Markov Decision Process.
    M = (S', A, O, R, T, C, φ: S'×C → O, p(s'|c), p(c))
    Context distribution p(c) specifies which tasks/levels to sample.
    """
    state_dim:        int        # S' — underlying state space dimension
    action_dim:       int
    obs_dim:          int        # O — observation dimension
    context_dim:      int        # C — context parameter dimension
    context_observed: bool       # True → policy sees c in obs; False → context is hidden
    gamma:            float = 0.99

    def is_pomdp(self) -> bool:
        """If context is hidden (unobserved), the CMDP is a POMDP for the agent."""
        return not self.context_observed


# ── Subset CMDP (training / testing restriction) ──────────────────────────────
# §3 Definition 2: restrict a CMDP to a subset of contexts C' ⊆ C.
# The restricted CMDP M|_{C'} uses a renormalized context distribution p'(c).
# Training context set C_train and testing context set C_test may be disjoint.

@dataclass
class SubsetCMDP:
    """
    §3 Definition 2: CMDP restricted to a subset of contexts.
    Used to define training-set and testing-set CMDPs from the same full CMDP.
    """
    parent_cmdp:   CMDP
    context_ids:   list[int]   # C' — the retained context IDs (subset of C)
    split:         str = "train"   # "train" | "test"


# ── Zero-Shot Policy Transfer (ZSPT) problem ──────────────────────────────────
# §3 Definition 3: the formal class of ZSG problems.
# Objective: learn policy π: H[O, A] → A on M|_{C_train} such that
#   J(π) = Ε(π, M|_{C_test}) is maximized.
# The policy is non-Markovian in general (can use full history) — allows
# within-episode adaptation via recurrent architectures.
# No additional training allowed on test contexts.

@dataclass
class ZSPTProblem:
    """
    §3 Definition 3: Zero-Shot Policy Transfer problem instance.
    Produced by choosing a CMDP and a train/test context split.
    """
    cmdp:            CMDP
    train_contexts:  SubsetCMDP
    test_contexts:   SubsetCMDP
    n_train_samples: int     # N_s — number of environment samples allowed during training
    n_train_episodes: int    # N_e — number of episodes allowed during training


# ── Controllable context variant ──────────────────────────────────────────────
# §3 Definition 4: some algorithms can adjust the context distribution p_train(c)
# during training, as long as only training contexts are sampled.
# Enables curriculum design (e.g., prioritized level replay), automatic environment
# generation, and adaptive difficulty.

@dataclass
class ControllableZSPT(ZSPTProblem):
    """
    §3 Definition 4: ZSPT where the training context distribution can be shaped.
    Constraint: p_train(c) = 0 for c ∉ C_train (no test context access).
    Used by curriculum learning and automatic environment generation methods.
    """
    context_dist_controllable: bool = True


# ── Generalisation gap ────────────────────────────────────────────────────────
# §3: analogous to supervised learning generalisation gap.
# ZSG gap(π) = J(π, M|_{C_train}) - J(π, M|_{C_test})
# Positive gap → policy is overfitting to training contexts.
# Caveat: gap of 0 does NOT imply good performance (a random policy also has gap ≈ 0).
# Recommendation: use test performance as primary metric; gap as auxiliary.

def generalisation_gap(
    return_train: float,   # expected return on training context distribution
    return_test:  float,   # expected return on test context distribution
) -> float:
    """
    §3: ZSG gap = train return − test return.
    Positive → overfitting to training contexts.
    Zero → NOT guaranteed to be good (random policy achieves gap ≈ 0 trivially).
    """
    return return_train - return_test


# ── Context variation taxonomy ─────────────────────────────────────────────────
# §4 (environment descriptions): four types of what can vary across context-MDPs.
# Most real benchmarks combine multiple types.

class ContextVariationType(str, Enum):
    STATE_VARIATION       = "state_variation"
    # Initial state distribution p(s'|c) varies — different start positions,
    # object arrangements, or level layouts. Most common (76% of 55 surveyed envs).

    OBSERVATION_VARIATION = "observation_variation"
    # Emission function φ(s', c) varies — visual distractors, textures, camera angles.
    # Second most common (53%). Easier to engineer than dynamics variation.

    DYNAMICS_VARIATION    = "dynamics_variation"
    # Transition function T((s,c), a) varies — different physics, friction, gravity.
    # Present in 35% of environments; requires parameterizable simulation.

    REWARD_VARIATION      = "reward_variation"
    # Reward function R(s', c) varies — different goals or objectives.
    # Present in 36% of environments. Requires communicating the goal to the agent
    # to satisfy the Principle of Unchanged Optimality.


# ── Benchmark context set taxonomy ────────────────────────────────────────────
# §4: two approaches to designing the context set.

class ContextSetType(str, Enum):
    PCG = "pcg"
    # Procedural Content Generation (black-box): context = random seed.
    # Single parameter controls entire MDP generation. Researcher has no direct
    # control over which factors of variation are activated.
    # Example: OpenAI Procgen — context is a level seed.
    # Limitation: the only meaningful protocol variation is the number of training seeds.

    CONTROLLABLE = "controllable"
    # White-box PCG: context = explicit parameter vector with named factors.
    # Factors may be discrete (cardinal: unordered choices; ordinal: ordered)
    # or continuous (implicitly ordinal).
    # Example: Distracting Control Suite — context controls color, background, camera angle.
    # Enables fine-grained ablations across factor types.


# ── Evaluation protocols ───────────────────────────────────────────────────────
# §4: three classes for PCG environments (the only meaningful variation is context count).

class EvaluationProtocol(str, Enum):
    SINGLE_CONTEXT   = "single_context"     # train on 1 level — standard (non-generalisation) RL
    FEW_CONTEXTS     = "few_contexts"       # train on small set (e.g., Procgen 200 seeds)
    FULL_DISTRIBUTION = "full_distribution" # train on all possible contexts → tests peak capacity


# ── Compositional generalisation types ────────────────────────────────────────
# §3 (supervised learning background, extended to RL): five forms from Hupkes et al.
# These apply to structured (controllable) environments where context factors are named.

class CompositionalGenType(str, Enum):
    SYSTEMATICITY    = "systematicity"     # recombine known parts in new configurations
    PRODUCTIVITY     = "productivity"      # extend beyond lengths seen in training
    SUBSTITUTIVITY   = "substitutivity"    # replace components with synonyms (e.g., new colors)
    LOCALISM         = "localism"          # whether composition operations are local vs. global
    OVERGENERALISATION = "overgeneralisation"  # robustness to exceptions


# ── Additional structural assumptions ─────────────────────────────────────────
# §3: beyond the CMDP formalism, specific structural assumptions make ZSG tractable.
# Paper surveys several promising families.

@dataclass
class BlockMDPAssumption:
    """
    §3: Block MDP — a latent structure assumption.
    Assumes a decodable mapping from high-dimensional observation to a small latent state.
    Observation function φ may also depend on context (Block Contextual MDP).
    Enables representation learning that disentangles relevant from irrelevant features.
    Useful when only irrelevant context factors change at test time.
    """
    latent_state_dim: int    # much smaller than observation dim
    decodable:        bool = True   # one-to-many mapping from latent to observation exists


@dataclass
class FactoredMDPAssumption:
    """
    §3: Factored MDP — sparse one-step dynamics over independent state factors.
    Useful for object-oriented environments; contextual factors can map onto
    state factors for structured generalisation.
    CMDPs are trivially factored MDPs with two factors (state + context),
    but additional factoring captures more structure.
    """
    n_state_factors: int
    sparse_dynamics: bool = True   # most factors don't interact → sparser transition table


# ── IID vs. out-of-distribution split ─────────────────────────────────────────
# §3: two fundamental assumptions about how train/test contexts relate.
# IID: train and test contexts drawn from the same underlying distribution
#      (Procgen: 200 training seeds uniform from full distribution).
# OOD (out-of-distribution): train and test environments are from different
#      distributions — analogous to domain shift in supervised learning.
#      Key instance: sim-to-real transfer.

@dataclass
class TrainTestRelationship:
    """§3: characterization of the relationship between training and testing context sets."""
    is_iid:         bool    # True → drawn from same distribution; False → OOD split
    shift_factors:  list[str] = field(default_factory=list)  # which context factors shift
    note:           str = ""

IID_EXAMPLE = TrainTestRelationship(
    is_iid=True,
    note="Procgen: 200 training seeds sampled uniformly; test set is full distribution",
)
OOD_EXAMPLE = TrainTestRelationship(
    is_iid=False,
    shift_factors=["dynamics", "visual"],
    note="sim-to-real: simulation → physical world; dynamics and appearance change",
)


# ── Summary of recommendations ─────────────────────────────────────────────────
# §6 (Discussion): key recommendations from the survey.
# (1) Purely PCG approach to benchmarks is insufficient: researchers cannot control
#     which factors vary, making ablations impossible and conflating different ZSG problems.
# (2) Fast online adaptation within a single episode (via recurrent policy) is underexplored.
# (3) Offline RL ZSG and reward-function variation are underexplored settings.
# (4) No Free Lunch: improving one ZSG sub-problem may harm another — specify which.
# (5) Test performance is primary metric; generalisation gap is auxiliary only.

@dataclass
class SurveyRecommendations:
    """§6: high-level recommendations from the survey."""
    benchmark_recommendation:    str = (
        "prefer controllable environments over pure PCG; PCG precludes fine-grained ablations"
    )
    evaluation_recommendation:   str = (
        "use test performance as primary metric; generalisation gap as auxiliary only"
    )
    underexplored_method_areas:  list[str] = field(default_factory=lambda: [
        "fast online adaptation within a single episode",
        "novel architectures for ZSG",
        "model-based RL for ZSG",
        "offline RL ZSG",
        "reward-function variation benchmarks",
    ])
    no_free_lunch_caveat:        str = (
        "improving generalisation in some settings may harm others; "
        "research must specify the exact ZSG sub-problem being targeted"
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cmdp_observed_vs_unobserved() -> None:
    # §3: observed context → MDP; unobserved context → POMDP
    cmdp_observed   = CMDP(state_dim=16, action_dim=4, obs_dim=20, context_dim=4,
                           context_observed=True)
    cmdp_unobserved = CMDP(state_dim=16, action_dim=4, obs_dim=16, context_dim=4,
                           context_observed=False)
    assert not cmdp_observed.is_pomdp()
    assert cmdp_unobserved.is_pomdp()


def test_example_generalisation_gap() -> None:
    # §3: gap > 0 → overfitting to training; gap = 0 does NOT imply good performance
    gap_overfit = generalisation_gap(return_train=0.9, return_test=0.5)
    assert gap_overfit > 0.0

    gap_random = generalisation_gap(return_train=0.01, return_test=0.01)
    assert abs(gap_random) < 1e-9   # random policy: zero gap, but still bad performance


def test_example_context_variation_taxonomy() -> None:
    # §4: most environments combine multiple types of context variation
    dominant_types = [ContextVariationType.STATE_VARIATION,
                      ContextVariationType.OBSERVATION_VARIATION]
    # 76% state, 53% observation across 55 surveyed environments
    assert ContextVariationType.STATE_VARIATION in dominant_types


def test_example_pcg_vs_controllable() -> None:
    # §4: PCG limits evaluation protocols to number of training seeds only
    pcg = ContextSetType.PCG
    ctrl = ContextSetType.CONTROLLABLE
    # Controllable allows ablations: vary one factor at a time
    assert pcg != ctrl   # conceptually distinct design philosophies


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full benchmark table (§4 Table 1) — 55 environments with type, context
#            set, variation type columns; too specific to model as typed structures
# uncovered: methods taxonomy (§5) — categorises ZSG methods into regularisation,
#            data augmentation, representation learning, architectural, and meta-RL;
#            survey of ~100+ papers; individual method details not captured here
# uncovered: curriculum learning and prioritized level replay (§5) — PLR adjusts
#            p_train(c) to sample levels that maximize learning signal; implementable
#            via the ControllableZSPT abstraction but not detailed here
# uncovered: multi-agent and MARL ZSG — explicitly out of scope in the paper
# uncovered: theoretical work on generalisation bounds in RL — also out of scope
# uncovered: detailed comparison table of prior CMDP formalisms (Hi-MDP, GHP-MDP,
#            ADAPT, DARLA, CMDP by Hallak et al.) — formalised in §3 Remarks
