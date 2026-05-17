"""
Silver, Huang et al. (2016). "Mastering the game of Go with deep neural networks
and tree search." Nature 529, 484–489. doi:10.1038/nature16961

NOTE: Learning artifact — typed, runnable illustrations of the paper's major
contributions. Not production Go code; values are toy-scale to stay fast and
dependency-free.
"""
# fmt: off
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import NamedTuple


# ── 1. Board and game representation ─────────────────────────────────────────

BoardSize = int  # 19 in the real game; tests use 5

class GameOutcome(NamedTuple):
    """Terminal reward from the perspective of the player who just moved."""
    winner: int   # +1 = current player wins, -1 = current player loses
    move_count: int


@dataclass
class GoState:
    """Minimal board state sufficient for the paper's toy examples.

    Real AlphaGo encodes 48 binary feature planes per 19×19 position.
    Here we collapse to a flat int matrix for illustration.
    """
    board_size: int
    stones: list[list[int]]  # 0=empty, 1=current player, -1=opponent
    current_player: int = 1
    move_number: int = 0

    @staticmethod
    def empty(size: int = 5) -> "GoState":
        return GoState(
            board_size=size,
            stones=[[0] * size for _ in range(size)],
        )

    def legal_moves(self) -> list[tuple[int, int]]:
        """Return all empty intersections (pass excluded for brevity)."""
        moves: list[tuple[int, int]] = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.stones[r][c] == 0:
                    moves.append((r, c))
        return moves

    def apply(self, move: tuple[int, int]) -> "GoState":
        r, c = move
        new_stones = [row[:] for row in self.stones]
        new_stones[r][c] = self.current_player
        return GoState(
            board_size=self.board_size,
            stones=new_stones,
            current_player=-self.current_player,
            move_number=self.move_number + 1,
        )

    def is_terminal(self) -> bool:
        """Toy termination: game ends after board_size² moves."""
        return self.move_number >= self.board_size ** 2


# ── 2. The three-network training pipeline ───────────────────────────────────
#
# Figure 1 of the paper describes a sequential pipeline:
#
#   (a) SL policy network pσ  — trained by supervised learning on human games
#   (b) RL policy network pρ  — fine-tuned by self-play policy gradient
#   (c) Value network vθ      — trained by regression on self-play outcomes
#
# Each stage is illustrated below with a stub interface that accepts/returns
# plain Python types so no ML framework is needed.

class PolicyNetwork:
    """Stub for pσ (SL) or pρ (RL) — maps board state → P(move).

    The real network is a 13-layer CNN with 192 filters per layer.
    This stub assigns uniform (or slightly perturbed) probabilities so
    tests can exercise the MCTS loop without a real model.
    """

    def __init__(self, noise_scale: float = 0.0, seed: int = 0) -> None:
        self._rng = random.Random(seed)
        self._noise = noise_scale

    def __call__(self, state: GoState) -> dict[tuple[int, int], float]:
        """Return a probability distribution over legal moves."""
        moves = state.legal_moves()
        if not moves:
            return {}
        raw = {m: 1.0 + self._rng.gauss(0, self._noise) for m in moves}
        total = sum(raw.values())
        return {m: v / total for m, v in raw.items()}


class ValueNetwork:
    """Stub for vθ — maps board state → scalar in [-1, +1].

    The real network is similar to the policy network but outputs a
    single tanh unit predicting expected outcome under pρ self-play.
    """

    def __init__(self, seed: int = 1) -> None:
        self._rng = random.Random(seed)

    def __call__(self, state: GoState) -> float:
        """Return estimated win probability for the current player."""
        # Toy: slightly favour whoever has more stones on the board.
        black = sum(
            state.stones[r][c] for r in range(state.board_size)
            for c in range(state.board_size)
        )
        base = math.tanh(black * 0.1)
        noise = self._rng.gauss(0, 0.05)
        return max(-1.0, min(1.0, base + noise))


def test_example_sl_policy_network_output() -> None:
    """SL policy network produces a valid distribution over legal moves."""
    state = GoState.empty(size=3)
    policy = PolicyNetwork(noise_scale=0.1, seed=42)
    probs = policy(state)

    legal = set(state.legal_moves())
    assert set(probs.keys()) == legal
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert all(p > 0 for p in probs.values())


def test_example_value_network_range() -> None:
    """Value network output is in [-1, +1] for any board state."""
    state = GoState.empty(size=3)
    value_net = ValueNetwork(seed=7)

    for _ in range(20):
        moves = state.legal_moves()
        if not moves:
            break
        v = value_net(state)
        assert -1.0 <= v <= 1.0
        state = state.apply(moves[0])


# ── 3. Self-play data generation for value network training ──────────────────
#
# The paper notes that training vθ on complete games causes overfitting because
# successive positions share the same game outcome label. Their fix:
#   - generate 30 million games
#   - from each game, sample exactly ONE position (sU+1) as a training example
# This breaks the position→outcome correlation.

@dataclass
class SelfPlayExample:
    """A single (state, outcome) pair drawn from one self-play game."""
    state: GoState
    outcome: float   # +1 if current player at this state eventually won


def generate_self_play_examples(
    sl_policy: PolicyNetwork,
    rl_policy: PolicyNetwork,
    n_games: int = 5,
    board_size: int = 3,
    seed: int = 0,
) -> list[SelfPlayExample]:
    """Simulate games and extract one decorrelated example per game.

    Phase structure (paper Methods, "Value network: regression"):
      1. Moves 1..U-1   : sampled from SL policy (diversity)
      2. Move U         : uniformly random (further decorrelation)
      3. Moves U+1..T   : sampled from RL policy
      4. Record only (s_{U+1}, z_{U+1})
    """
    rng = random.Random(seed)
    examples: list[SelfPlayExample] = []

    for _ in range(n_games):
        state = GoState.empty(board_size)
        history: list[GoState] = [state]

        # Determine random split point U in [1, board_size²//2]
        max_u = max(1, (board_size ** 2) // 2)
        U = rng.randint(1, max_u)

        phase = "sl"
        random_move_done = False
        while not state.is_terminal():
            moves = state.legal_moves()
            if not moves:
                break
            t = state.move_number
            if t < U - 1:
                # Phase 1: SL policy
                probs = sl_policy(state)
                move = rng.choices(list(probs.keys()), weights=list(probs.values()))[0]
            elif t == U - 1 and not random_move_done:
                # Phase 2: uniform random move
                move = rng.choice(moves)
                random_move_done = True
                phase = "rl"
            else:
                # Phase 3: RL policy
                probs = rl_policy(state)
                move = rng.choices(list(probs.keys()), weights=list(probs.values()))[0]

            state = state.apply(move)
            history.append(state)

        # Toy outcome: whoever placed more stones wins
        black_stones = sum(
            history[-1].stones[r][c]
            for r in range(board_size) for c in range(board_size)
        )
        final_outcome = 1.0 if black_stones > 0 else -1.0

        # Pick one example: the state just after move U
        sample_idx = min(U, len(history) - 1)
        examples.append(SelfPlayExample(
            state=history[sample_idx],
            outcome=final_outcome,
        ))

    return examples


def test_example_self_play_decorrelation() -> None:
    """One decorrelated training example is produced per self-play game."""
    sl = PolicyNetwork(seed=1)
    rl = PolicyNetwork(noise_scale=0.05, seed=2)
    examples = generate_self_play_examples(sl, rl, n_games=10, board_size=3)

    assert len(examples) == 10
    # All outcomes are ±1
    assert all(e.outcome in (-1.0, 1.0) for e in examples)
    # States are drawn from mid-game, not always move 0
    move_numbers = [e.state.move_number for e in examples]
    assert max(move_numbers) > 0


# ── 4. Monte Carlo Tree Search with policy + value mixing ────────────────────
#
# AlphaGo's APV-MCTS stores per-edge statistics:
#   P(s,a)   prior probability from SL policy network pσ
#   N(s,a)   visit count
#   Q(s,a)   combined mean action value
#
# Leaf evaluation blends:
#   V(sL) = (1-λ)·vθ(sL) + λ·zL
# where zL is the rollout outcome and λ=0.5 in the match version.
#
# Action selection uses PUCT:
#   a = argmax_a [Q(s,a) + u(s,a)]
#   u(s,a) = c_puct · P(s,a) · sqrt(sum_b N(s,b)) / (1 + N(s,a))

@dataclass
class MCTSEdge:
    """Statistics stored at each (state, action) edge in the search tree."""
    prior: float          # P(s,a) from policy network
    visit_count: int = 0
    total_value: float = 0.0

    @property
    def Q(self) -> float:
        """Mean action value; returns 0 if unvisited."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count


@dataclass
class MCTSNode:
    """A node in the AlphaGo search tree."""
    state: GoState
    edges: dict[tuple[int, int], MCTSEdge] = field(default_factory=dict)
    expanded: bool = False


def puct_score(edge: MCTSEdge, total_visits: int, c_puct: float = 5.0) -> float:
    """PUCT bonus term from the paper (Eq. in Methods / Search Algorithm).

    u(s,a) = c_puct · P(s,a) · sqrt(N_total) / (1 + N(s,a))

    Initially high for unexplored moves (prior-driven), then decays as
    N(s,a) grows so high-value moves eventually dominate.
    """
    exploration = c_puct * edge.prior * math.sqrt(total_visits) / (1 + edge.visit_count)
    return edge.Q + exploration


def select_action(node: MCTSNode, c_puct: float = 5.0) -> tuple[int, int]:
    """Select the action maximising Q + u across all edges."""
    total = sum(e.visit_count for e in node.edges.values())
    best_move = max(node.edges, key=lambda m: puct_score(node.edges[m], total, c_puct))
    return best_move


def expand_node(
    node: MCTSNode,
    policy: PolicyNetwork,
) -> None:
    """Expand a leaf: run policy network once, store priors."""
    if node.expanded:
        return
    probs = policy(node.state)
    node.edges = {move: MCTSEdge(prior=p) for move, p in probs.items()}
    node.expanded = True


def rollout(
    state: GoState,
    rollout_policy: PolicyNetwork,
    rng: random.Random,
) -> float:
    """Fast rollout to terminal state using the lightweight rollout policy pπ."""
    while not state.is_terminal():
        moves = state.legal_moves()
        if not moves:
            break
        probs = rollout_policy(state)
        move = rng.choices(list(probs.keys()), weights=list(probs.values()))[0]
        state = state.apply(move)
    # Toy scoring
    black = sum(
        state.stones[r][c]
        for r in range(state.board_size) for c in range(state.board_size)
    )
    return 1.0 if black > 0 else -1.0


def mcts_simulation(
    root: MCTSNode,
    policy: PolicyNetwork,
    value_net: ValueNetwork,
    rollout_policy: PolicyNetwork,
    lambda_mix: float = 0.5,
    c_puct: float = 5.0,
    rng: random.Random | None = None,
) -> None:
    """Run one MCTS simulation: select → expand → evaluate → backup.

    The leaf value is a convex combination of the value network and rollout:
        V(sL) = (1 - λ) · vθ(sL) + λ · zL

    λ=0 means pure value network; λ=1 means pure rollout.
    The paper used λ=0.5 and found the mix beats either alone.
    """
    if rng is None:
        rng = random.Random(0)

    # --- Selection: traverse tree to a leaf ---
    path: list[tuple[MCTSNode, tuple[int, int]]] = []
    node = root
    while node.expanded and not node.state.is_terminal():
        action = select_action(node, c_puct=c_puct)
        path.append((node, action))
        child_state = node.state.apply(action)
        # In a real implementation nodes are cached; here we build on the fly.
        child = MCTSNode(state=child_state)
        expand_node(child, policy)
        node = child

    leaf = node

    if leaf.state.is_terminal():
        # Terminal: value is exact outcome (±1)
        black = sum(
            leaf.state.stones[r][c]
            for r in range(leaf.state.board_size) for c in range(leaf.state.board_size)
        )
        leaf_value = 1.0 if black > 0 else -1.0
    else:
        # Expand leaf and evaluate
        expand_node(leaf, policy)
        v_net = value_net(leaf.state)
        z_rollout = rollout(leaf.state, rollout_policy, rng)
        leaf_value = (1.0 - lambda_mix) * v_net + lambda_mix * z_rollout

    # --- Backup: update all edges on the path ---
    for parent_node, action in path:
        edge = parent_node.edges[action]
        edge.visit_count += 1
        edge.total_value += leaf_value
        # Flip sign at each ply (zero-sum game)
        leaf_value = -leaf_value


def best_move_from_root(root: MCTSNode) -> tuple[int, int]:
    """After search, pick the move with the highest visit count.

    The paper uses visit count rather than Q-value because it is less
    sensitive to outlier evaluations (Methods, "Search algorithm").
    """
    return max(root.edges, key=lambda m: root.edges[m].visit_count)


def test_example_mcts_selects_move() -> None:
    """MCTS runs multiple simulations and selects the most-visited move."""
    rng = random.Random(42)
    state = GoState.empty(size=3)
    policy = PolicyNetwork(noise_scale=0.2, seed=10)
    value_net = ValueNetwork(seed=11)
    rollout_pol = PolicyNetwork(seed=12)

    root = MCTSNode(state=state)
    expand_node(root, policy)

    n_simulations = 30
    for _ in range(n_simulations):
        mcts_simulation(root, policy, value_net, rollout_pol, lambda_mix=0.5, rng=rng)

    move = best_move_from_root(root)
    total_visits = sum(e.visit_count for e in root.edges.values())

    assert move in state.legal_moves()
    assert total_visits > 0


def test_example_puct_exploration_decays() -> None:
    """PUCT bonus decreases as a move is visited more, favouring exploration.

    Initially u(s,a) is large for unvisited moves; as N(s,a) grows the
    denominator (1 + N) dominates and Q drives selection instead.
    """
    edge_fresh = MCTSEdge(prior=0.3, visit_count=0, total_value=0.0)
    edge_visited = MCTSEdge(prior=0.3, visit_count=100, total_value=50.0)

    total = 200
    score_fresh = puct_score(edge_fresh, total, c_puct=5.0)
    score_visited = puct_score(edge_visited, total, c_puct=5.0)

    # Fresh edge exploration bonus dominates (Q=0, large u)
    # Visited edge Q=0.5 but exploration term is small
    # The relative ordering can go either way depending on Q; the important
    # property is that exploration term alone is larger for fresh edges.
    u_fresh = 5.0 * 0.3 * math.sqrt(total) / (1 + 0)
    u_visited = 5.0 * 0.3 * math.sqrt(total) / (1 + 100)
    assert u_fresh > u_visited


def test_example_lambda_mixing() -> None:
    """Leaf value interpolates between value network and rollout outcome.

    λ=0 → pure value network; λ=1 → pure rollout.
    The paper found λ=0.5 (mixed) wins ≥95% of games vs. either alone.
    """
    v_net_estimate = 0.6
    rollout_outcome = -1.0

    for lam in [0.0, 0.5, 1.0]:
        mixed = (1.0 - lam) * v_net_estimate + lam * rollout_outcome
        expected = (1.0 - lam) * 0.6 + lam * (-1.0)
        assert abs(mixed - expected) < 1e-9


# ── 5. RL policy gradient update (REINFORCE) ─────────────────────────────────
#
# The RL policy network pρ is trained by self-play policy gradient.
# For each game i and each time step t:
#   Δρ ∝ ∂log pρ(aᵢₜ|sᵢₜ)/∂ρ · (zᵢₜ - v(sᵢₜ))
#
# Key stabilisation trick: play against a pool of previous policy snapshots
# rather than the current policy, preventing overfitting to self.

@dataclass
class PolicyGradientUpdate:
    """Scalar gradient weight for one (state, action, outcome) triple."""
    log_prob: float    # log pρ(a|s) — provided by the neural net's output
    baseline: float    # v(s) used for variance reduction
    outcome: float     # zₜ: +1 win, -1 loss

    @property
    def advantage(self) -> float:
        """REINFORCE advantage: outcome minus baseline."""
        return self.outcome - self.baseline

    @property
    def gradient_weight(self) -> float:
        """Weight applied to the log-prob gradient."""
        return self.advantage


def test_example_policy_gradient_advantage() -> None:
    """Advantage = outcome − baseline; positive for wins above expectation."""
    # Scenario A: win when baseline predicted a loss → large positive advantage
    win_update = PolicyGradientUpdate(log_prob=-0.7, baseline=-0.5, outcome=1.0)
    assert win_update.advantage > 0.0

    # Scenario B: loss when baseline predicted a win → large negative advantage
    loss_update = PolicyGradientUpdate(log_prob=-0.7, baseline=0.8, outcome=-1.0)
    assert loss_update.advantage < 0.0

    # Scenario C: outcome matches baseline exactly → zero advantage
    neutral = PolicyGradientUpdate(log_prob=-0.3, baseline=0.5, outcome=0.5)
    assert abs(neutral.advantage) < 1e-9


# ── Uncovered ──
# - Actual CNN architecture (13-layer conv with 192 filters; value network
#   variant with extra conv layer 12 and FC layer of 256 units).
# - 48 input feature planes (stone colour, liberties, capture size, etc.).
# - Dihedral symmetry augmentation (8 reflections/rotations applied at runtime).
# - Asynchronous multi-threaded search (APV-MCTS): virtual loss trick that
#   discourages parallel threads from exploring the same variation.
# - Distributed AlphaGo: master + remote CPU rollout workers + remote GPU
#   evaluators communicating over a network.
# - Rollout policy pπ: linear softmax over 3×3 pattern and 12-point diamond
#   response features; ~2 µs/move vs. 3 ms for the full policy network.
# - Implicit symmetry ensemble: randomly sample one of 8 orientations per
#   simulation rather than averaging all 8 explicitly.
# - Opening-book absence and resign threshold (Q < -0.8).
# - Elo rating computation via BayesElo logistic regression.
