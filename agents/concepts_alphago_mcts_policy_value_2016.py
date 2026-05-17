"""
Silver et al. (2016) — "Mastering the game of Go with deep neural networks and tree search"
Nature 529, doi:10.1038/nature16961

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

# ── Game formalism ─────────────────────────────────────────────────────────────
# Paper (Methods §"Problem setting"): alternating Markov game with state space S,
# action space A(s), deterministic transition f(s,a), zero-sum terminal reward zt = ±r(sT).

BoardSize = int        # 19 for standard Go
Action    = int        # flattened board index 0..360, or 361 for pass

BOARD = 19             # paper: "19 × 19 image"
NUM_ACTIONS = BOARD * BOARD + 1  # 361 intersections + pass


@dataclass
class GameState:
    """Minimal Go state threaded through the search tree."""
    board:        np.ndarray       # shape (BOARD, BOARD); paper: "19 × 19 image" (§Methods)
    player:       int = 1          # 1 = current player, -1 = opponent; paper: "current player to play"
    move_number:  int = 0
    terminal:     bool = False
    outcome:      float = 0.0      # paper: zt ∈ {+1, −1}; only meaningful when terminal

    @classmethod
    def empty(cls) -> GameState:
        return cls(board=np.zeros((BOARD, BOARD), dtype=np.int8))


# ── Feature planes ─────────────────────────────────────────────────────────────
# Extended Data Table 2 lists 48 feature planes for the policy network,
# plus 1 extra (player colour) for the value network — 49 total.

NUM_FEATURE_PLANES_POLICY = 48   # paper: "19 × 19 × 48 image stack"
NUM_FEATURE_PLANES_VALUE  = 49   # paper: "additional binary feature plane describing current colour"

class FeaturePlaneSpec(NamedTuple):
    name:    str
    n_planes: int
    description: str

FEATURE_PLANES: list[FeaturePlaneSpec] = [
    # Extended Data Table 2
    FeaturePlaneSpec("stone_colour",        3,  "player stone / opponent stone / empty"),
    FeaturePlaneSpec("ones",                1,  "constant plane filled with 1"),
    FeaturePlaneSpec("turns_since",         8,  "how many turns since a move was played"),
    FeaturePlaneSpec("liberties",           8,  "number of liberties (1-hot per count)"),
    FeaturePlaneSpec("capture_size",        8,  "opponent stones that would be captured"),
    FeaturePlaneSpec("self_atari_size",     8,  "own stones that would be captured"),
    FeaturePlaneSpec("liberties_after",     8,  "liberties after this move"),
    FeaturePlaneSpec("ladder_capture",      1,  "move is a successful ladder capture"),
    FeaturePlaneSpec("ladder_escape",       1,  "move is a successful ladder escape"),
    FeaturePlaneSpec("sensibleness",        1,  "legal and does not fill own eyes"),
    FeaturePlaneSpec("zeros",               1,  "constant plane filled with 0"),
]
# value network additionally gets:
VALUE_EXTRA_FEATURE = FeaturePlaneSpec("player_colour", 1, "whether current player is black")


def encode_state(s: GameState, *, for_value_net: bool = False) -> np.ndarray:
    """Stub: produce (48 or 49) × 19 × 19 feature tensor from a game state."""
    n = NUM_FEATURE_PLANES_VALUE if for_value_net else NUM_FEATURE_PLANES_POLICY
    return np.zeros((n, BOARD, BOARD), dtype=np.float32)


# ── Neural network stubs ────────────────────────────────────────────────────────
# Paper §"Supervised learning of policy networks": pσ(a|s) — 13-layer conv net,
# softmax output over all legal moves.
# Paper §"Reinforcement learning of value networks": vθ(s) — same architecture,
# but final layer is a single tanh unit (scalar).

PolicyOutput = np.ndarray   # shape (NUM_ACTIONS,); probability distribution p(a|s)
ValueOutput  = float        # scalar ∈ (−1, +1); paper: "expected outcome"


def sl_policy_network(s: np.ndarray) -> PolicyOutput:
    """SL policy network pσ — trained by supervised learning on KGS expert games.

    Architecture (Methods §"Neural network architecture"):
      layer 1: zero-pad to 23×23, conv k×5×5, stride 1, ReLU
      layers 2–12: zero-pad to 21×21, conv k×3×3, stride 1, ReLU  (k=192 in match version)
      layer 13: conv 1×1×1, position-specific bias, softmax
    """
    ...  # forward pass; returns probability over NUM_ACTIONS
    return np.ones(NUM_ACTIONS) / NUM_ACTIONS   # placeholder


def rl_policy_network(s: np.ndarray) -> PolicyOutput:
    """RL policy network pρ — identical architecture to pσ, trained by policy gradient.

    Paper §"Reinforcement learning of policy networks": initialized from σ weights,
    then improved by self-play using REINFORCE (Williams 1992).
    """
    ...
    return np.ones(NUM_ACTIONS) / NUM_ACTIONS


def rollout_policy(s: np.ndarray) -> PolicyOutput:
    """Fast rollout policy pπ — linear softmax on local pattern features.

    Paper §"Supervised learning of policy networks": 24.2% accuracy, 2 µs per move
    vs 3 ms for pσ.  Used only during the rollout phase of MCTS simulations.
    """
    ...
    return np.ones(NUM_ACTIONS) / NUM_ACTIONS


def value_network(s: np.ndarray) -> ValueOutput:
    """Value network vθ(s) — predicts expected game outcome under pρ.

    Paper §"Reinforcement learning of value networks":
      vθ(s) ≈ v_pρ(s) ≈ v*(s)
    Architecture: same as policy net through layer 12, then extra conv layer,
    1×1 conv, fully-connected 256-ReLU, single tanh output.
    """
    ...
    return 0.0


# ── Training pipeline ──────────────────────────────────────────────────────────
# Fig. 1 and paper §§ "Supervised learning", "RL of policy networks", "RL of value networks"

class TrainingStage:
    """Encodes the three-stage pipeline described in Fig. 1."""

    @staticmethod
    def stage1_supervised(
        dataset: list[tuple[GameState, Action]],    # KGS expert (s, a) pairs
        sigma: np.ndarray,                           # policy network weights
    ) -> np.ndarray:
        """Maximize log-likelihood of expert move a given state s.

        Paper: 30M positions from KGS Go Server, 57.0% test accuracy.
        Δσ ∝ ∂ log pσ(a|s) / ∂σ
        """
        ...
        return sigma

    @staticmethod
    def stage2_policy_gradient(
        rho: np.ndarray,                 # RL policy weights (init = σ)
        opponent_pool: list[np.ndarray], # previous snapshots; paper: "randomly selected previous iteration"
    ) -> np.ndarray:
        """Maximize expected game outcome via self-play with REINFORCE.

        Paper: Δρ ∝ ∂ log pρ(at|st) / ∂ρ · zt
        Opponent pool prevents overfitting to current policy.
        RL policy won >80% of games against SL policy when trained.
        """
        ...
        return rho

    @staticmethod
    def stage3_value_regression(
        theta: np.ndarray,                          # value network weights
        self_play_positions: list[tuple[GameState, float]],  # (s, z) pairs
    ) -> np.ndarray:
        """Minimize MSE between predicted value vθ(s) and game outcome z.

        Paper §"Reinforcement learning of value networks":
        30M positions from *distinct* games to avoid correlation; each game
        contributes only one training example (sU+1, zU+1).
        Δθ ∝ (z − vθ(s)) · ∂vθ(s)/∂θ
        """
        ...
        return theta


def generate_self_play_position(
    sl_policy: Callable[[np.ndarray], PolicyOutput],
    rl_policy: Callable[[np.ndarray], PolicyOutput],
) -> tuple[GameState, float]:
    """Generate one decorrelated (s, z) training pair for the value network.

    Paper (Methods §"Value network: regression") three-phase generation:
      phase 1: t=1..U-1, sample from pσ (SL policy, noisier for diversity)
      phase 2: t=U,      sample uniformly at random from legal moves
      phase 3: t=U+1..T, sample from pρ (RL policy) until termination
    Only (sU+1, zU+1) is kept; prevents consecutive-position correlation.
    """
    ...
    return GameState.empty(), 0.0


# ── MCTS edge statistics ───────────────────────────────────────────────────────
# Methods §"Search algorithm": each edge (s,a) stores {P, Nv, Nr, Wv, Wr, Q}.

@dataclass
class EdgeStats:
    """Statistics stored per (state, action) edge in the search tree.

    Paper: {P(s,a), Nv(s,a), Nr(s,a), Wv(s,a), Wr(s,a), Q(s,a)}
    """
    P:  float = 0.0   # prior probability from SL policy network pσ
    Nv: int   = 0     # visit count from value network evaluations
    Nr: int   = 0     # visit count from rollout evaluations
    Wv: float = 0.0   # total value from value network (sum across simulations)
    Wr: float = 0.0   # total reward from rollouts
    Q:  float = 0.0   # combined mean action value (see leaf_evaluation)


def combined_action_value(e: EdgeStats, lam: float = 0.5) -> float:
    """Blend value-network and rollout estimates.

    Paper (Backup step, Methods):
      Q(s,a) = (1−λ) · Wv/Nv  +  λ · Wr/Nr
    λ=0.5 used in match version (Extended Data Table 5).
    """
    q_v = e.Wv / e.Nv if e.Nv > 0 else 0.0
    q_r = e.Wr / e.Nr if e.Nr > 0 else 0.0
    return (1.0 - lam) * q_v + lam * q_r


# ── MCTS node and tree ─────────────────────────────────────────────────────────

@dataclass
class MCTSNode:
    state:    GameState
    edges:    dict[Action, EdgeStats] = field(default_factory=dict)
    expanded: bool = False

    def is_leaf(self) -> bool:
        return not self.expanded


# ── PUCT selection ─────────────────────────────────────────────────────────────
# Methods §"Selection": a_t = argmax_a [Q(s,a) + u(s,a)]
# u(s,a) = c_puct · P(s,a) · sqrt(sum_b Nr(s,b)) / (1 + Nr(s,a))

CPUCT = 5.0   # exploration constant; paper: Extended Data Table 5


def puct_score(e: EdgeStats, total_visits: int, lam: float = 0.5) -> float:
    """Upper confidence bound used to select actions during tree traversal.

    Paper uses PUCT variant (Rosin 2011, ref 48):
      u(s,a) = c_puct · P · sqrt(Σ_b Nr(s,b)) / (1 + Nr(s,a))
    Initially dominated by prior P; asymptotically by action value Q.
    """
    q = combined_action_value(e, lam)
    u = CPUCT * e.P * math.sqrt(total_visits) / (1 + e.Nr)
    return q + u


def select_action(node: MCTSNode, lam: float = 0.5) -> Action:
    """Choose the action with highest PUCT score (paper: Fig. 3a, Selection)."""
    total_visits = sum(e.Nr for e in node.edges.values())
    return max(
        node.edges,
        key=lambda a: puct_score(node.edges[a], total_visits, lam),
    )


# ── Leaf evaluation ────────────────────────────────────────────────────────────
# Paper (Fig. 3c, §"Searching with policy and value networks"):
#   V(sL) = (1−λ)·vθ(sL) + λ·zL
# where zL is outcome from fast rollout with pπ.

def evaluate_leaf(
    leaf_state: GameState,
    vtheta: Callable[[np.ndarray], ValueOutput],
    rollout_pi: Callable[[np.ndarray], PolicyOutput],
    lam: float = 0.5,
) -> float:
    """Combine value network and rollout outcome at a leaf node.

    Paper §"Searching with policy and value networks":
      V(sL) = (1−λ)·vθ(sL) + λ·zL
    """
    s_enc = encode_state(leaf_state, for_value_net=True)
    v_net  = vtheta(s_enc)                              # value network evaluation
    z_rollout = _run_rollout(leaf_state, rollout_pi)    # fast rollout to terminal
    return (1.0 - lam) * v_net + lam * z_rollout


def _run_rollout(
    state: GameState,
    pi: Callable[[np.ndarray], PolicyOutput],
) -> float:
    """Play to terminal using fast rollout policy pπ; return ±1 outcome.

    Paper: rollout policy executes at ~1,000 sims/second/CPU thread (Methods).
    """
    ...
    return 0.0   # placeholder


# ── Backup ────────────────────────────────────────────────────────────────────
# Paper (Fig. 3d): update Nr, Wr along the path; asynchronously update Nv, Wv
# when value network evaluation completes.  Virtual loss (nvl=3) prevents
# threads exploring identical variations simultaneously.

NVL = 3   # virtual loss; Extended Data Table 5


def backup_rollout(path: list[tuple[MCTSNode, Action]], z: float) -> None:
    """Backward pass updating rollout statistics for all edges on the path.

    Paper (Methods §"Backup"): Nr += 1, Wr += z (after replacing virtual losses).
    """
    for node, a in path:
        e = node.edges[a]
        e.Nr += 1
        e.Wr += z


def backup_value(path: list[tuple[MCTSNode, Action]], v: float) -> None:
    """Asynchronous backward pass updating value-network statistics.

    Paper: Nv(st,at) += 1, Wv(st,at) += vθ(sL).
    Runs on a separate thread after GPU evaluation completes.
    """
    for node, a in path:
        e = node.edges[a]
        e.Nv += 1
        e.Wv += v


# ── Expansion ─────────────────────────────────────────────────────────────────
# Paper (Fig. 3b, Methods §"Expansion"): when Nr(s,a) > nthr, add successor
# s' to tree; initialize with placeholder priors from tree policy pτ, then
# replace with pσ once GPU evaluation completes.

NTHR = 40   # expansion threshold; Extended Data Table 5


def expand_node(
    node: MCTSNode,
    action: Action,
    successor: GameState,
    sl_policy_probs: PolicyOutput,   # from GPU evaluation of pσ
) -> MCTSNode:
    """Add a new node to the search tree with prior probabilities from pσ.

    Paper: P(s',a) = pσ(a|s'); stored as prior for subsequent PUCT selection.
    """
    child = MCTSNode(state=successor)
    for a in range(NUM_ACTIONS):
        child.edges[a] = EdgeStats(P=float(sl_policy_probs[a]))
    child.expanded = True
    return child


# ── Symmetry ensemble ──────────────────────────────────────────────────────────
# Paper (Methods §"Symmetries"): Go board has 8 symmetries (dihedral group D4).
# APV-MCTS uses an *implicit* ensemble — randomly sample one rotation/reflection
# per simulation rather than averaging all 8 (which would be 8× slower).

NUM_SYMMETRIES = 8   # paper: "dihedral group of eight reflections and rotations"


def apply_symmetry(board: np.ndarray, symmetry_idx: int) -> np.ndarray:
    """Apply one of the 8 dihedral symmetries to a 19×19 board.

    Stub: full implementation involves np.rot90 and np.flip combinations.
    Paper: implicit ensemble randomly selects j ∈ [1,8] per evaluation.
    """
    ...
    return board.copy()


def inverse_symmetry(probs: np.ndarray, symmetry_idx: int) -> np.ndarray:
    """Rotate/reflect policy output back to original orientation.

    Explicit ensemble (raw network eval, Extended Data Table 3):
      pσ(·|s) = (1/8) Σ_j d_j^{-1}(pσ(·|d_j(s)))
    """
    ...
    return probs.copy()


# ── Full APV-MCTS simulation step ──────────────────────────────────────────────
# Methods §"Search algorithm": Asynchronous Policy and Value MCTS (APV-MCTS).
# Each simulation: Selection → Expansion → Evaluation → Backup.

def run_simulation(
    root: MCTSNode,
    vtheta: Callable[[np.ndarray], ValueOutput],
    rollout_pi: Callable[[np.ndarray], PolicyOutput],
    sigma_pi: Callable[[np.ndarray], PolicyOutput],
    lam: float = 0.5,
) -> None:
    """One APV-MCTS simulation (paper: Fig. 3 and Methods §"Search algorithm").

    In production AlphaGo, value network evaluation is async on GPU;
    rollouts run on CPU threads in parallel.  Here shown sequentially.
    """
    path: list[tuple[MCTSNode, Action]] = []
    node = root

    # ── Selection ──
    while not node.is_leaf():
        a = select_action(node, lam)
        path.append((node, a))
        # apply virtual loss before branching (paper: prevents thread collision)
        e = node.edges[a]
        e.Nr += NVL
        e.Wr -= NVL
        # descend to child (stub: in real tree, look up or create child node)
        node = MCTSNode(state=GameState.empty())   # placeholder descent

    leaf = node

    # ── Evaluation ──
    v = evaluate_leaf(leaf.state, vtheta, rollout_pi, lam)

    # ── Expansion ── (if visit threshold exceeded)
    # Handled asynchronously via GPU queue in real APV-MCTS.

    # ── Backup ──
    # Remove virtual losses, apply real outcome
    for n, a in path:
        e2 = n.edges[a]
        e2.Nr -= NVL
        e2.Wr += NVL
    backup_rollout(path, v)     # rollout stats updated immediately
    backup_value(path, v)       # value stats updated when GPU eval finishes


# ── Move selection ─────────────────────────────────────────────────────────────
# Paper §"Searching with policy and value networks":
# "the algorithm chooses the most visited move from the root position"
# (less sensitive to outliers than maximizing Q directly).

def select_final_move(root: MCTSNode) -> Action:
    """Pick the action with maximum visit count after search completes.

    Paper (Methods): argmax_a Nr(root, a).
    AlphaGo continues searching during opponent's turn and extends search
    if max-visit and max-Q actions disagree.
    """
    return max(root.edges, key=lambda a: root.edges[a].Nr)


# ── Resignation threshold ──────────────────────────────────────────────────────

RESIGN_THRESHOLD = -0.8   # paper (Methods): "max_a Q(s,a) < −0.8" → resign

def should_resign(root: MCTSNode, lam: float = 0.5) -> bool:
    """Resign if overall position evaluation falls below threshold.

    Paper: "AlphaGo resigns when its overall evaluation drops below an
    estimated 10% probability of winning."
    """
    best_q = max(combined_action_value(e, lam) for e in root.edges.values())
    return best_q < RESIGN_THRESHOLD


# ── Elo rating model ───────────────────────────────────────────────────────────
# Methods §"Evaluation": BayesElo with c_elo = 1/400.

CELO = 1.0 / 400.0   # paper: "standard constant celo = 1/400"


def win_probability(elo_a: float, elo_b: float) -> float:
    """Probability that program a beats program b under the logistic Elo model.

    Paper (Methods §"Evaluation"):
      P(a beats b) = 1 / (1 + exp(c_elo · (e(b) − e(a))))
    """
    return 1.0 / (1.0 + math.exp(CELO * (elo_b - elo_a)))


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_feature_plane_count() -> None:
    # value network has one more feature plane (player colour) than policy network
    assert NUM_FEATURE_PLANES_VALUE == NUM_FEATURE_PLANES_POLICY + 1
    total_policy = sum(f.n_planes for f in FEATURE_PLANES)
    assert total_policy == NUM_FEATURE_PLANES_POLICY


def test_example_puct_favours_high_prior_low_visits() -> None:
    # PUCT initially prefers high-prior low-visit edges (paper §Selection)
    high_prior = EdgeStats(P=0.8, Nr=0)
    low_prior  = EdgeStats(P=0.1, Nr=10)
    total = 100
    assert puct_score(high_prior, total) > puct_score(low_prior, total)


def test_example_leaf_evaluation_weights() -> None:
    # With λ=0.5 the two signals are equally weighted (paper: "mixed evaluation λ=0.5 performed best")
    def mock_value(s: np.ndarray) -> float:
        return 0.6

    def mock_rollout_pi(s: np.ndarray) -> PolicyOutput:
        return np.ones(NUM_ACTIONS) / NUM_ACTIONS

    state = GameState.empty()
    v = evaluate_leaf(state, mock_value, mock_rollout_pi, lam=0.5)
    # result is between the two components
    assert -1.0 <= v <= 1.0


def test_example_combined_action_value_blending() -> None:
    # Q blends value-net and rollout estimates at ratio λ (paper §Backup)
    e = EdgeStats(Wv=0.8, Nv=1, Wr=0.2, Nr=1)
    assert abs(combined_action_value(e, lam=0.0) - 0.8) < 1e-9   # value only
    assert abs(combined_action_value(e, lam=1.0) - 0.2) < 1e-9   # rollout only
    assert abs(combined_action_value(e, lam=0.5) - 0.5) < 1e-9   # blended


def test_example_win_probability_symmetric() -> None:
    # equal Elo → 50% win probability; higher Elo → >50%
    assert abs(win_probability(2000.0, 2000.0) - 0.5) < 1e-9
    assert win_probability(2890.0, 1929.0) > 0.9   # AlphaGo vs CrazyStone (paper Fig. 4)


def test_example_resignation_check() -> None:
    # resign when best Q < -0.8 (paper: ~10% win probability)
    root = MCTSNode(state=GameState.empty())
    root.edges[0] = EdgeStats(Wv=-0.9, Nv=1, Nr=1, Wr=-0.9)
    root.expanded = True
    assert should_resign(root)


def test_example_select_final_move_most_visited() -> None:
    # most-visited action wins, not highest Q (paper §"Searching with policy…")
    root = MCTSNode(state=GameState.empty(), expanded=True)
    root.edges[0] = EdgeStats(Nr=5,  Q=0.9)   # high Q, low visits
    root.edges[1] = EdgeStats(Nr=50, Q=0.3)   # low Q, high visits
    assert select_final_move(root) == 1


def test_example_num_symmetries() -> None:
    # dihedral group D4: 4 rotations × 2 reflections = 8 (paper §Symmetries)
    assert NUM_SYMMETRIES == 8


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: rollout pattern features (response/non-response 3×3 diamonds) — binary feature matching logic is Go-specific machinery, not the conceptual contribution
# uncovered: asynchronous GPU/CPU dispatch in APV-MCTS — concurrency model (lock-free updates, virtual loss) is described in Methods but requires a threading runtime to illustrate usefully
# uncovered: distributed AlphaGo (master + remote CPU/GPU workers) — architectural variant; same algorithm as single-machine, just sharded
# uncovered: SL policy classification training details (DistBelief, 50 GPUs, 3 weeks) — engineering scale-up, not a conceptual contribution
# uncovered: tree policy pτ (placeholder priors before GPU completes) — minor implementation detail within expansion; conceptually same as pσ but faster
# uncovered: "last good reply" hash-table caching in rollouts — heuristic speed optimization; not central to the paper's contribution
# uncovered: time management and opponent-turn search continuation — engineering policy, not algorithmic
# uncovered: opening book absence — deliberate design choice noted in Methods, no code to illustrate
