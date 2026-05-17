"""
Dayan & Balleine (2002) — "Reward, Motivation, and Reinforcement Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── States, Actions, and the Maze Task ────────────────────────────────────────
# The paper introduces a two-room maze (Figure 1) to ground its argument.
# State b (blue light) → choose U(p) or D(own); only D leads to state g.
# State g (green light) → choose L(eft) or R(ight) for outcomes OL / OR.

State  = str   # "b" or "g"  (paper: states / conditioned stimuli / rooms)
Action = str   # "U", "D", "L", "R"

@dataclass
class MazeTask:
    """Two-room sequential decision task from Figure 1.

    Captures the transition function and reward schedule used throughout
    the paper to contrast actor-critic, advantages, and incentive learning.
    """
    # Reward available at OL (food); 0 when satiated or devalued
    reward_OL: float = 2.0
    reward_OR: float = 0.0  # water outcome (separate US)
    reward_OU: float = 0.0  # null outcome at U

    def transition(self, state: State, action: Action) -> tuple[State | None, float]:
        """Return (next_state, immediate_reward).  None = terminal exit."""
        if state == "b":
            if action == "D":
                return "g", 0.0   # instrumental contingency: b→g via D
            elif action == "U":
                return None, self.reward_OU  # exit without reward
        elif state == "g":
            if action == "L":
                return None, self.reward_OL  # outcome OL (food or nothing)
            elif action == "R":
                return None, self.reward_OR  # outcome OR (water or nothing)
        raise ValueError(f"Unknown state/action pair: {state!r}, {action!r}")


# ── Policy ─────────────────────────────────────────────────────────────────────
# paper: "a policy is a parameterized specification of how likely each action is
# to be chosen at each state" (§ The Actor-Critic)

Policy = dict[State, dict[Action, float]]  # state → {action → probability}

def uniform_policy() -> Policy:
    """Initial policy: equal probability for all actions at each state."""
    return {
        "b": {"U": 0.5, "D": 0.5},
        "g": {"L": 0.5, "R": 0.5},
    }

def optimal_policy() -> Policy:
    """Optimal policy for the food-reward case: always D at b, L at g."""
    return {
        "b": {"U": 0.0, "D": 1.0},
        "g": {"L": 1.0, "R": 0.0},
    }


# ── Critic: State Values V(s) ──────────────────────────────────────────────────
# paper: "the critic … evaluates states under policies in terms of the average
# future reward starting from each" (§ The Actor-Critic)
# V(g) = p_L * r_OL + p_R * r_OR   (Equation 1)
# V(b) = p_D * V(g)                 (Equation 3, self-consistency)

def compute_values(policy: Policy, task: MazeTask) -> dict[State, float]:
    """Exact value computation for the two-state maze under a given policy."""
    p_L = policy["g"]["L"]
    p_D = policy["b"]["D"]
    V_g = p_L * task.reward_OL + (1 - p_L) * task.reward_OR  # Eq. 1
    V_b = p_D * V_g                                           # Eq. 3
    return {"b": V_b, "g": V_g}


# ── Temporal Difference (TD) Error δ ──────────────────────────────────────────
# paper: "the TD error, usually called δ … is just this inconsistency [between
# successive value predictions]" (§ The Actor-Critic)
# δ = r + V(s') - V(s)   (for one-step transitions; γ=1 assumed throughout)
# Proposed to match phasic dopamine cell activation (Schultz et al., 1997).

def td_error(
    reward: float,
    value_current: float,
    value_next: float,   # 0.0 if terminal
) -> float:
    """Scalar temporal difference prediction error δ (paper: δ)."""
    return reward + value_next - value_current


# ── Q Values and Advantages ────────────────────────────────────────────────────
# The paper's central formal innovation is replacing the actor-critic's direct
# policy update with advantage-based learning (Baird, 1993; cited § New Model).
#
# Q_a(s) = expected total reward if action a is taken at s, then policy followed
# A_a(s) = Q_a(s) - V(s)    (Equation 4)
#
# A_D(b) = 0.6 - 0.3 = 0.3   (worked example, Figure 1 policy)
# A_U(b) = 0.0 - 0.3 = -0.3

def compute_q_values(policy: Policy, task: MazeTask) -> dict[State, dict[Action, float]]:
    """Q(s, a) for the two-state maze."""
    values = compute_values(policy, task)
    V_g    = values["g"]
    return {
        "b": {
            "D": V_g,              # going D leads to g; Q_D(b) = V(g)
            "U": task.reward_OU,   # going U exits immediately
        },
        "g": {
            "L": task.reward_OL,
            "R": task.reward_OR,
        },
    }

def compute_advantages(policy: Policy, task: MazeTask) -> dict[State, dict[Action, float]]:
    """A(s, a) = Q(s, a) - V(s).  Eq. 4."""
    q      = compute_q_values(policy, task)
    values = compute_values(policy, task)
    adv: dict[State, dict[Action, float]] = {}
    for state, actions in q.items():
        adv[state] = {a: q[state][a] - values[state] for a in actions}
    return adv

def advantage_error(td: float, advantage: float) -> float:
    """Error signal for updating the advantage of the executed action.

    δ_A = δ - A_a(s)   (Equation 5)
    The same phasic dopamine signal δ that trains the critic also provides
    the target for advantage learning in the new model.
    """
    return td - advantage   # Eq. 5


# ── Pavlovian Motivational System ─────────────────────────────────────────────
# Figure 2 and surrounding discussion describe two CS→value pathways:
#   1. Direct:   CS → appetitive affective system  (dopamine-independent;
#                     subject to instant motivational gating only via reexposure)
#   2. Indirect: CS → US representation → motivational gate M → appetitive system
#                     (sensitive to hunger/thirst state instantly)
#
# The motivational gate M is US-specific: hydration gates fluid USs,
# nutritional state gates food USs (Davidson et al., 1997 salt/fat example).

@dataclass
class MotivationalState:
    """Primary drives that gate CS→US→affective connections (paper: gate M)."""
    hunger:   float = 1.0   # 0 = satiated, 1 = fully deprived
    thirst:   float = 1.0
    # US-specific gates allow selective devaluation (e.g., shift to lipoprivic state)
    salt_dep: float = 0.0

@dataclass
class PavlovianCS:
    """A conditioned stimulus with two routes to the appetitive system."""
    direct_strength:   float   # CS → appetitive pathway (plastic; learned)
    indirect_strength: float   # CS → US → M → appetitive pathway (stimulus substitution)

    def appetitive_value(self, us_gate: float) -> float:
        """Combined Pavlovian incentive value of the CS.

        The gate us_gate is the relevant motivational variable (hunger or thirst).
        When us_gate ≈ 0 (satiated), indirect contribution collapses immediately;
        direct contribution requires reexposure/incentive learning to update.
        """
        return self.direct_strength + self.indirect_strength * us_gate


# ── Incentive Learning ─────────────────────────────────────────────────────────
# Key distinction from Pavlovian values: instrumental incentive values do NOT
# update instantly when motivational state shifts.  They require the animal to
# re-experience the outcome in the new motivational state ("incentive learning").
# (§ Instrumental Values; Balleine & Dickinson, 1994)
#
# This means the instrumental system uses a forward/predictive model of outcomes
# rather than a direct affective signal — actions encode action-outcome (A-O)
# contingencies, not just stimulus-response (S-R) mappings.

@dataclass
class InstrumentalAction:
    """An instrumental action with an encoded outcome representation."""
    action:          Action
    outcome_taste:   float   # hedonic value learned via insular cortex / amygdala
    # advantage accumulates over acquisition; → 0 marks habit formation
    advantage:       float   = 0.0
    is_habit:        bool    = False   # True once advantage collapses to 0

    def update_outcome_value(self, new_taste: float) -> None:
        """Incentive learning: reexposure updates encoded outcome value.

        Called after the animal consumes the outcome in the new motivational state.
        Pavlovian values do not require this step; instrumental ones do.
        """
        self.outcome_taste = new_taste

    def check_habit_transition(self, threshold: float = 0.05) -> None:
        """Habit forms when advantage of the optimal action → 0 (§ New Model)."""
        if abs(self.advantage) < threshold:
            self.is_habit = True


# ── Actor Update Rule (Advantage-Based) ───────────────────────────────────────
# Once the advantage of the optimal action reaches 0, the action is "born" as
# a stimulus-response habit; only Pavlovian motivational value V(s) modulates it.

def policy_improvement_step(
    policy:    Policy,
    adv:       dict[State, dict[Action, float]],
    lr:        float = 0.1,
) -> Policy:
    """Soft policy improvement proportional to advantages.

    Actions with positive advantage are favored; deeply negative ones are
    removed from competition (paper: "dipped below the baseline", § New Model).
    Uses a simple exponentiated-gradient update as a stand-in for the
    cortico-striato-thalamo-cortical competition loops assumed by the model.
    """
    new_policy: Policy = {}
    for state, actions in policy.items():
        logits  = {a: actions[a] + lr * adv[state][a] for a in actions}
        # softmax normalization
        exp_vals = {a: float(np.exp(v)) for a, v in logits.items()}
        total    = sum(exp_vals.values())
        new_policy[state] = {a: exp_vals[a] / total for a in exp_vals}
    return new_policy


# ── Pavlovian-Instrumental Transfer (PIT) ─────────────────────────────────────
# Pavlovian CSs exert an excitatory effect on instrumental performance (§ Actions,
# Habits, and Incentives).  Selective PIT: a CS paired with the same US as the
# instrumental outcome facilitates that specific action.
#
# Neural substrate: dopaminergic activity in nucleus accumbens shell (Wyvell &
# Berridge, 2000; Corbit et al., 2001).  Core lesions abolish devaluation
# sensitivity but not PIT; shell lesions abolish PIT but not devaluation —
# double dissociation.

@dataclass
class PITEffect:
    """Modulation of instrumental vigor by a concurrent Pavlovian CS."""
    cs_reinforcer: str      # what the CS predicts (e.g. "food", "water")
    cs_strength:   float    # associative strength of the CS

    def transfer_boost(self, action_reinforcer: str, dopamine_level: float) -> float:
        """Excitatory boost to action vigor from a Pavlovian CS.

        Selective when cs_reinforcer == action_reinforcer (Colwill & Rescorla, 1988).
        Scaled by dopaminergic activity in the accumbens shell.
        """
        if self.cs_reinforcer == action_reinforcer:
            return self.cs_strength * dopamine_level   # selective PIT
        return 0.0


# ── Opponent Dopamine/Serotonin System ───────────────────────────────────────
# Brief sketch from §Discussion: serotonin (dorsal raphe) proposed as aversive
# opponent to dopamine (Daw, Kakade, & Dayan, 2002).
# Phasic serotonin → aversive events; tonic serotonin → long-run average reward.

@dataclass
class OpponentMotivation:
    """Appetitive-aversive opponency (Figure 2 extension, §Discussion)."""
    dopamine_phasic:    float   # δ_DA: TD prediction error for appetitive events
    serotonin_phasic:   float   # δ_5HT: prediction error for aversive events
    serotonin_tonic:    float   # long-run average reward signal

    def net_motivational_signal(self) -> float:
        """Net drive after opponent subtraction."""
        return self.dopamine_phasic - self.serotonin_phasic


# ── Exploration vs. Exploitation ─────────────────────────────────────────────
# §Discussion flags tonic (non-phasic) dopamine as a possible exploration signal
# (Kakade & Dayan, 2001, 2002).  Represented here as a callable bonus.

ExplorationBonus = Callable[[State, Action], float]

def dopamine_exploration_bonus(
    visit_count: dict[tuple[State, Action], int],
    scale: float = 1.0,
) -> ExplorationBonus:
    """Count-based exploration bonus, proxy for tonic dopamine modulation."""
    def bonus(state: State, action: Action) -> float:
        n = visit_count.get((state, action), 0)
        return scale / (1.0 + n)
    return bonus


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_value_computation() -> None:
    # Reproduce the paper's worked values for the policy in Figure 1:
    # p_L(g)=0.3, p_D(b)=0.5 → V(g)=0.6, V(b)=0.3
    task   = MazeTask(reward_OL=2.0)
    policy = {"b": {"U": 0.5, "D": 0.5}, "g": {"L": 0.3, "R": 0.7}}
    values = compute_values(policy, task)
    assert abs(values["g"] - 0.6) < 1e-9   # Eq. 1
    assert abs(values["b"] - 0.3) < 1e-9   # Eq. 3

def test_example_advantage_calculation() -> None:
    # A_D(b) = Q_D(b) - V(b) = 0.6 - 0.3 = 0.3  (paper example, Eq. 4)
    task   = MazeTask(reward_OL=2.0)
    policy = {"b": {"U": 0.5, "D": 0.5}, "g": {"L": 0.3, "R": 0.7}}
    adv    = compute_advantages(policy, task)
    assert abs(adv["b"]["D"] - 0.3)  < 1e-9
    assert abs(adv["b"]["U"] - (-0.3)) < 1e-9

def test_example_advantage_error() -> None:
    # δ_A = δ - A_D(b)  (Eq. 5)
    # After choosing D at b, δ = r + V(g) - V(b) = 0 + 0.6 - 0.3 = 0.3
    # A_D(b) = 0.3  →  δ_A = 0.3 - 0.3 = 0.0  (optimal: no update needed)
    delta  = td_error(reward=0.0, value_current=0.3, value_next=0.6)
    a_err  = advantage_error(td=delta, advantage=0.3)
    assert abs(a_err) < 1e-9

def test_example_pavlovian_gating() -> None:
    # CS value collapses when animal is satiated (gate → 0): indirect path cut off.
    # Direct path persists until incentive learning (reexposure) updates it.
    cs     = PavlovianCS(direct_strength=0.3, indirect_strength=0.7)
    hungry = cs.appetitive_value(us_gate=1.0)   # = 1.0  (full drive)
    sated  = cs.appetitive_value(us_gate=0.0)   # = 0.3  (only direct path)
    assert abs(hungry - 1.0) < 1e-9
    assert abs(sated  - 0.3) < 1e-9

def test_example_incentive_learning() -> None:
    # Devaluation does NOT immediately affect instrumental performance.
    # Only after reexposure (update_outcome_value) does the advantage change.
    action = InstrumentalAction(action="L", outcome_taste=1.0, advantage=0.5)
    # Before incentive learning — advantage unchanged despite motivational shift
    assert action.outcome_taste == 1.0
    # After reexposure to the devalued outcome
    action.update_outcome_value(new_taste=-0.5)
    assert action.outcome_taste == -0.5

def test_example_habit_transition() -> None:
    # Habit forms when optimal action advantage → 0 (Figure 3A, §New Model).
    action = InstrumentalAction(action="D", outcome_taste=1.0, advantage=0.02)
    action.check_habit_transition(threshold=0.05)
    assert action.is_habit

def test_example_selective_pit() -> None:
    # Selective PIT: CS paired with food facilitates food-earning action only.
    pit        = PITEffect(cs_reinforcer="food", cs_strength=0.8)
    food_boost = pit.transfer_boost(action_reinforcer="food",  dopamine_level=1.0)
    water_boost= pit.transfer_boost(action_reinforcer="water", dopamine_level=1.0)
    assert food_boost  > 0.0
    assert water_boost == 0.0

def test_example_policy_improvement() -> None:
    # After one improvement step, D at b should have higher probability.
    task    = MazeTask(reward_OL=2.0)
    policy  = uniform_policy()
    adv     = compute_advantages(policy, task)
    new_pol = policy_improvement_step(policy, adv, lr=0.5)
    assert new_pol["b"]["D"] > new_pol["b"]["U"]   # D favored by positive advantage


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: conditioned reinforcement status (instrumental vs. Pavlovian) — paper
#   notes the empirical question is unresolved; no model stub added
# uncovered: full actor-critic with separate VTA/SNc dopamine projections — the
#   paper critiques this model rather than proposing a novel implementation
# uncovered: aversive/inhibitory Pavlovian conditioning and extinction — §Discussion
#   flags this as a gap; affective opponency sketch (OpponentMotivation) is minimal
# uncovered: dimensionality curse in forward models (chess lookahead analogy,
#   §New Model) — conceptual point only; no algorithm to illustrate
# uncovered: dopamine receptor subtype segregation (D1/D4 direct vs. D2/D3
#   indirect striatal pathways, §Discussion) — would require neural circuit code
#   well outside this paper's formal contribution
# uncovered: endogenous opiate / ventral pallidum hedonic "liking" system —
#   §Discussion proposes it as substrate for incentive learning but no formal model
#   is given
