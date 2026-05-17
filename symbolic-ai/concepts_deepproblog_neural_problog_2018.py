"""
Manhaeve et al. (2018) — "DeepProbLog: Neural Probabilistic Logic Programming"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Optional
import numpy as np

# ── ProbLog Background ────────────────────────────────────────────────────────

# ProbLog program = probabilistic facts F + rules R (§3).
# Each probabilistic fact is "p :: f" meaning f is true with probability p.
# A possible world w_F is determined by a subset F ⊆ F of true probabilistic facts.
# P(query q) = sum over worlds containing q of P(world).

class ProbFact:
    """A probabilistic fact p :: f (§3).

    The probability p ∈ [0, 1] is either fixed (given) or learned (marked
    with t(p) notation in ProbLog, meaning trainable parameter).
    """
    def __init__(self, predicate: str, prob: float, trainable: bool = False) -> None:
        self.predicate = predicate   # ground atom f
        self.prob = prob             # P(f is true)
        self.trainable = trainable   # True when p should be updated by gradient descent


class NeuralAnnotatedDisjunction:
    """Neural annotated disjunction (nAD): nn(m_q, t, u) :: q(t, u1) ; … ; q(t, un) (§3).

    Extends ProbLog's annotated disjunction (AD) by sourcing probabilities from
    a neural network model m_q rather than scalar parameters.
    The neural network output is a softmax distribution over possible values ~u.
    """
    def __init__(
        self,
        model_id: str,              # identifier of the neural network model
        input_terms: list[str],     # ground terms fed as input to the network
        output_values: list[str],   # possible output values u1, …, un
        output_probs: list[float],  # softmax probabilities from the network
    ) -> None:
        self.model_id = model_id
        self.input_terms = input_terms
        self.output_values = output_values
        assert len(output_probs) == len(output_values)
        assert abs(sum(output_probs) - 1.0) < 1e-6, "softmax must sum to 1"
        self.output_probs = output_probs

    def as_problog_facts(self) -> list[ProbFact]:
        """Convert nAD to equivalent ProbLog probabilistic facts (§3).

        DeepProbLog directly inherits ProbLog's semantics by treating the nAD
        as a regular AD with probabilities supplied by the neural network.
        """
        return [
            ProbFact(f"{self.model_id}_{v}", p, trainable=True)
            for v, p in zip(self.output_values, self.output_probs)
        ]


# ── SDD / Boolean Formula Representation ─────────────────────────────────────

class SDDNode:
    """Node in a Sentential Decision Diagram (SDD) used for ProbLog inference (§4).

    ProbLog inference compiles a grounded logic program into a propositional
    formula and then into an SDD.  An SDD is a DAG where:
      - Leaf nodes carry probability labels from the probabilistic facts
      - OR nodes sum child probabilities (disjunction)
      - AND nodes multiply child probabilities (conjunction)

    This simplified representation stores the pre-computed probability and
    its gradient w.r.t. each parameter (the gradient semiring, §5).
    """
    def __init__(self, prob: float, grad: list[float]) -> None:
        self.prob = prob       # probability of this sub-formula
        self.grad = grad       # ∂prob / ∂θ_i for each learnable parameter θ_i


def sdd_or(a: SDDNode, b: SDDNode) -> SDDNode:
    """OR (⊕) operation in the gradient semiring: addition (§5, Eq. 2).

    (a1, a2) ⊕ (b1, b2) = (a1 + b1, a2 + b2)
    """
    prob = a.prob + b.prob
    grad = [ag + bg for ag, bg in zip(a.grad, b.grad)]
    return SDDNode(prob, grad)


def sdd_and(a: SDDNode, b: SDDNode) -> SDDNode:
    """AND (⊗) operation in the gradient semiring: product rule (§5, Eq. 3).

    (a1, a2) ⊗ (b1, b2) = (a1·b1,  b1·a2 + a1·b2)
    The gradient follows the product rule of differentiation.
    """
    prob = a.prob * b.prob
    grad = [b.prob * ag + a.prob * bg for ag, bg in zip(a.grad, b.grad)]
    return SDDNode(prob, grad)


def sdd_negation(node: SDDNode) -> SDDNode:
    """Negation for a probabilistic fact: L(¬f) = (1-p, -∇p) (§5, Eq. 8)."""
    prob = 1.0 - node.prob
    grad = [-g for g in node.grad]
    return SDDNode(prob, grad)


# ── Gradient Semiring Labels for Facts ───────────────────────────────────────

def label_fixed_fact(prob: float, n_params: int) -> SDDNode:
    """Label for a fixed-probability fact: (p, 0) (§5, Eq. 6).

    Fixed facts have no learnable parameters, so gradients are all zero.
    """
    return SDDNode(prob, [0.0] * n_params)


def label_trainable_fact(prob: float, param_index: int, n_params: int) -> SDDNode:
    """Label for a trainable probabilistic fact t(p_i) :: f_i: (p_i, e_i) (§5, Eq. 7).

    e_i is the one-hot vector selecting the i-th parameter — the gradient of
    p_i w.r.t. itself is 1, and w.r.t. all other parameters is 0.
    """
    grad = [0.0] * n_params
    grad[param_index] = 1.0
    return SDDNode(prob, grad)


def label_neural_fact(
    network_output: float,   # p_j = m_q(t)_j, the j-th softmax output
    output_index: int,       # j — which output of the nAD
    n_params: int,           # total number of learnable parameters in the program
    neural_param_start: int, # index into the global parameter vector for this nAD's outputs
) -> SDDNode:
    """Label for a neural AD fact: (m_q(t)_j, e_j) (§5, Eq. 9).

    Neural predicates are treated as trainable parameters from the logic side.
    The gradient flows through the SDD into the neural network during backprop.
    """
    grad = [0.0] * n_params
    grad[neural_param_start + output_index] = 1.0
    return SDDNode(network_output, grad)


# ── MNIST Addition Example (T1) ───────────────────────────────────────────────

def simulate_digit_classifier(image_index: int, seed: int = 0) -> list[float]:
    """Simulate a neural digit classifier softmax output (§6, T1).

    In DeepProbLog, the digit/2 neural predicate classifies an MNIST image X
    into digits 0..9:
      nn(m_digit, X, [0,..,9]) :: digit(X, 0) ; … ; digit(X, 9)
    This function returns a mock softmax distribution.
    """
    rng = np.random.default_rng(seed + image_index)
    logits = rng.standard_normal(10)
    exp_logits = np.exp(logits - float(np.max(logits)))
    probs = exp_logits / float(np.sum(exp_logits))
    return [float(p) for p in probs]


def deepproblog_addition_prob(
    probs_x: list[float],   # softmax over digits 0..9 for image X
    probs_y: list[float],   # softmax over digits 0..9 for image Y
    target_sum: int,        # target value Z = X + Y
) -> float:
    """P(addition(X, Y, Z)) via DeepProbLog inference (§6, T1).

    The program rule is:
      addition(X, Y, Z) :- digit(X, X2), digit(Y, Y2), Z is X2 + Y2.

    The success probability is computed by summing over all (d1, d2) pairs
    where d1 + d2 = target_sum, weighted by the neural network probabilities.
    This is exactly the ProbLog inference: the grounded program sums over
    all possible worlds consistent with the evidence.
    """
    prob = 0.0
    for d1 in range(10):
        for d2 in range(10):
            if d1 + d2 == target_sum:
                # Each pair forms one possible world with probability p(d1) * p(d2)
                prob += probs_x[d1] * probs_y[d2]
    return prob


def deepproblog_addition_gradient(
    probs_x: list[float],
    probs_y: list[float],
    target_sum: int,
) -> tuple[list[float], list[float]]:
    """∂P(addition(X,Y,Z)) / ∂p_X[d] and ∂P / ∂p_Y[d] for backprop (§5).

    Computes how the addition probability changes with each digit probability.
    These gradients flow back through the softmax layer into the CNN encoder.
    """
    # ∂P/∂p_X[d] = sum_{d2: d + d2 == target_sum} p_Y[d2]
    grad_x = [0.0] * 10
    grad_y = [0.0] * 10
    for d1 in range(10):
        for d2 in range(10):
            if d1 + d2 == target_sum:
                grad_x[d1] += probs_y[d2]
                grad_y[d2] += probs_x[d1]
    return grad_x, grad_y


# ── Cross-Entropy Loss and Learning ──────────────────────────────────────────

def cross_entropy_loss(predicted_prob: float, target_prob: float, eps: float = 1e-9) -> float:
    """Cross-entropy loss between predicted query probability and target (§5).

    Used in learning from entailment (§5): given pairs (query q, target P(q)),
    minimise L = E[(q,p)] -[ t·log(p_pred) + (1-t)·log(1-p_pred) ].
    For binary outcomes (target = 0 or 1):
    """
    p = max(min(predicted_prob, 1.0 - eps), eps)
    if target_prob == 1.0:
        return -math.log(p)
    elif target_prob == 0.0:
        return -math.log(1.0 - p)
    # For soft targets
    t = target_prob
    return -(t * math.log(p) + (1.0 - t) * math.log(1.0 - p))


# ── Coin-Ball Experiment (T6) ─────────────────────────────────────────────────

def coin_ball_win_prob(
    prob_heads: float,        # P(coin = heads) — learnable parameter
    prob_red_urn1: float,     # P(urn1 = red) — learnable parameter
    prob_red_urn2: float,     # P(urn2 = red) — learnable parameter
) -> float:
    """P(win) for the coin-ball game (§6, T6).

    Game rules (outcome/4 predicate):
      win if  (coin=heads AND ball1=red)
           OR (coin=heads AND ball2=red)
           OR (ball1_colour = ball2_colour)

    This implements the ProbLog inference over all possible worlds.
    """
    # Enumerate (coin_side, colour1, colour2)
    prob_win = 0.0
    for heads in [True, False]:
        p_coin = prob_heads if heads else (1.0 - prob_heads)
        for red1 in [True, False]:
            p_urn1 = prob_red_urn1 if red1 else (1.0 - prob_red_urn1)
            for red2 in [True, False]:
                p_urn2 = prob_red_urn2 if red2 else (1.0 - prob_red_urn2)
                # Winning conditions
                win = (
                    (heads and red1)   or
                    (heads and red2)   or
                    (red1 == red2)     # same colour (both red or both not red)
                )
                if win:
                    prob_win += p_coin * p_urn1 * p_urn2
    return prob_win


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_neural_ad_probs_sum_to_one() -> None:
    """nAD probabilities must sum to 1 (softmax normalised output)."""
    probs = simulate_digit_classifier(image_index=0)
    assert abs(sum(probs) - 1.0) < 1e-9


def test_deepproblog_addition_correct_sum() -> None:
    """P(addition(X, Y, 8)) should be highest when both images are likely 4."""
    probs_x = [0.0] * 10; probs_x[4] = 1.0   # confident prediction: digit 4
    probs_y = [0.0] * 10; probs_y[4] = 1.0   # confident prediction: digit 4
    p8 = deepproblog_addition_prob(probs_x, probs_y, target_sum=8)
    p7 = deepproblog_addition_prob(probs_x, probs_y, target_sum=7)
    assert abs(p8 - 1.0) < 1e-9   # 4 + 4 = 8 with probability 1
    assert abs(p7 - 0.0) < 1e-9   # not possible


def test_deepproblog_addition_gradient_shape() -> None:
    """Gradients must have the same shape as digit probs (10 values each)."""
    px = simulate_digit_classifier(0)
    py = simulate_digit_classifier(1)
    gx, gy = deepproblog_addition_gradient(px, py, target_sum=5)
    assert len(gx) == 10
    assert len(gy) == 10


def test_sdd_or_identity() -> None:
    """OR with zero-probability node should leave the other node unchanged."""
    a = SDDNode(0.3, [1.0, 0.0])
    zero = SDDNode(0.0, [0.0, 0.0])
    result = sdd_or(a, zero)
    assert abs(result.prob - 0.3) < 1e-9
    assert abs(result.grad[0] - 1.0) < 1e-9


def test_sdd_and_product_rule() -> None:
    """AND gradient must follow the product rule: d(a·b)/dθ = b·da/dθ + a·db/dθ."""
    a = SDDNode(0.6, [1.0, 0.0])   # d(a)/dθ1 = 1
    b = SDDNode(0.4, [0.0, 1.0])   # d(b)/dθ2 = 1
    result = sdd_and(a, b)
    assert abs(result.prob - 0.24) < 1e-9
    # d(a·b)/dθ1 = b · da/dθ1 + a · db/dθ1 = 0.4·1 + 0.6·0 = 0.4
    assert abs(result.grad[0] - 0.4) < 1e-9
    # d(a·b)/dθ2 = b · da/dθ2 + a · db/dθ2 = 0.4·0 + 0.6·1 = 0.6
    assert abs(result.grad[1] - 0.6) < 1e-9


def test_sdd_negation() -> None:
    """Negation: P(¬f) = 1 - P(f), gradient negated."""
    node = SDDNode(0.3, [1.0, -0.5])
    neg = sdd_negation(node)
    assert abs(neg.prob - 0.7) < 1e-9
    assert abs(neg.grad[0] - (-1.0)) < 1e-9
    assert abs(neg.grad[1] - 0.5) < 1e-9


def test_cross_entropy_loss_perfect_prediction() -> None:
    """Perfect prediction (prob=1 for target=1) should give near-zero loss."""
    loss = cross_entropy_loss(0.9999, 1.0)
    assert loss < 0.001


def test_coin_ball_always_wins_with_biased_coin() -> None:
    """With heads probability 1.0, win probability should be 1.0 (always wins)."""
    # If coin always heads, win condition (heads AND red1) OR (heads AND red2) covers all.
    # Specifically: any urn result leads to win since heads + any red is win.
    p_win = coin_ball_win_prob(prob_heads=1.0, prob_red_urn1=0.5, prob_red_urn2=0.5)
    assert abs(p_win - 1.0) < 1e-9


def test_coin_ball_same_colour_wins() -> None:
    """Same colour in both urns wins regardless of coin; test boundary probability."""
    # If coin never heads, still win when both urns same colour
    # P(both red) = 0.5*0.5=0.25, P(both not red) = 0.5*0.5=0.25 → P(win) = 0.5
    p_win = coin_ball_win_prob(prob_heads=0.0, prob_red_urn1=0.5, prob_red_urn2=0.5)
    assert abs(p_win - 0.5) < 1e-9


def test_label_trainable_fact_one_hot_grad() -> None:
    """Trainable fact at index i should have one-hot gradient vector."""
    n = 4
    node = label_trainable_fact(prob=0.3, param_index=2, n_params=n)
    assert abs(node.prob - 0.3) < 1e-9
    assert node.grad == [0.0, 0.0, 1.0, 0.0]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full ProbLog grounding engine — requires recursive rule instantiation w/ substitution
# uncovered: SDD compilation (Darwiche 2011) — requires knowledge compilation library
# uncovered: program induction tasks T3-T5 (Forth addition/sorting/WAPs) — require Forth interpreter
# uncovered: actual neural network training — requires PyTorch/autograd (not stdlib/numpy)
# uncovered: multi-digit addition generalization (T2) — requires recursive list-to-number logic
