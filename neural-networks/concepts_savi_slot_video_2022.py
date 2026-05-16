"""
Kipf et al. (2022) — "Conditional Object-Centric Learning from Video"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

# ── Slot representation ────────────────────────────────────────────────────────
# §2 (SAVi): K slots each hold a latent representation of one object (or background).
# Slots are permutation-equivariant: their ordering carries no information.
# Paper: S_t = [s¹_t, …, s^K_t] ∈ R^{K×D}

NUM_SLOTS = 11    # paper: K; 11 slots used in experiments (objects + background)
SLOT_DIM  = 128   # paper: D; slot feature dimension

@dataclass
class SlotSet:
    """
    Set of K latent slot representations at one time step; paper §2.
    Permutation-equivariant: no canonical ordering.
    """
    slots: np.ndarray   # shape (NUM_SLOTS, SLOT_DIM); paper: S_t

    @property
    def k(self) -> int:
        return int(self.slots.shape[0])


# ── Slot initialization: conditional vs unconditional ─────────────────────────
# §2 'Slot Initialization': slots can be seeded from object-location cues in the
# first frame (conditional) or sampled from a Gaussian (unconditional).
# Conditional cue types: center-of-mass coordinates, bounding boxes, or segmentation masks.

class ConditioningType:
    CENTER_OF_MASS = "com"    # paper: center of mass coordinates in first frame
    BOUNDING_BOX   = "bbox"   # paper: bounding box in first frame
    SEGMENTATION   = "segm"   # paper: segmentation mask in first frame
    UNCONDITIONAL  = "none"   # paper: random Gaussian sample; fully unsupervised

@dataclass
class SlotInitializer:
    """
    Encodes per-object conditioning cues into initial slot states; paper §2.
    Slots with no available cue (K > num_objects) are initialized to a fixed sentinel.
    """
    cue_type: str = ConditioningType.CENTER_OF_MASS

    def encode_cue(self, cue: np.ndarray) -> np.ndarray:
        """MLP for com/bbox; CNN for segmentation; paper §2 'Slot Initialization'."""
        # stub: project cue to SLOT_DIM via zero-padded linear embedding
        out = np.zeros(SLOT_DIM)
        n = min(len(cue.flat), SLOT_DIM)
        out[:n] = np.array(cue.flat)[:n]
        return out

    def initialize(self, cues: list[np.ndarray | None]) -> SlotSet:
        """
        Build initial S_0 from a list of per-object cues.
        Slots with cue=None receive a sentinel value (e.g. -1 for missing bbox); paper §2.
        """
        slots = []
        for cue in cues:
            if cue is not None:
                slots.append(self.encode_cue(cue))
            else:
                slots.append(np.full(SLOT_DIM, -1.0))  # paper: fixed sentinel
        while len(slots) < NUM_SLOTS:
            slots.append(np.full(SLOT_DIM, -1.0))
        return SlotSet(slots=np.array(slots[:NUM_SLOTS]))


# ── Encoder ────────────────────────────────────────────────────────────────────
# §2 'Encoder': CNN (5 conv layers + ReLU) + positional encoding + MLP per token.
# Produces a grid of N visual feature vectors h_t ∈ R^{N×D_enc}.

ENC_DIM  = 64    # paper: D_enc; encoder feature dimension

@dataclass
class FrameEncoder:
    """
    CNN encoder applied per video frame; paper §2 'Encoder'.
    Appends a learnable linear positional encoding before the final layer.
    """
    def encode(self, frame: np.ndarray) -> np.ndarray:
        """
        frame: (H, W, 3) RGB image.
        Returns: (N, ENC_DIM) where N = H * W after downsampling; paper: h_t.
        """
        h, w, _ = frame.shape
        n = (h // 4) * (w // 4)   # after 5 strided convolutions
        return np.zeros((n, ENC_DIM))  # stub


# ── Corrector: Slot Attention ──────────────────────────────────────────────────
# §2 'Corrector': Slot Attention updates each slot using slot-normalized cross-
# attention with the CNN features.  Normalization is over slots (not inputs),
# which forces slots to compete for visual evidence → decomposition.
# Paper eq. (1): A_t = softmax_K(k(h_t) · q(S_t)^T / √D)

def slot_attention(
    queries: np.ndarray,    # (K, D); paper: q(S_t)
    keys:    np.ndarray,    # (N, D); paper: k(h_t)
    values:  np.ndarray,    # (N, D); paper: v(h_t)
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slot Attention (Locatello et al., 2020) corrector step; paper §2 eq. (1).
    A_{t,n} = softmax over slots (K-dim) of dot-product similarities.
    Returns: updated slot values U_t ∈ R^{K×D} and attention maps A_t ∈ R^{N×K}.
    """
    # In practice k, q, v are learned linear projections to common dim D = queries.shape[-1]
    # stub: zero-pad or truncate keys to match queries dim
    D = queries.shape[-1]
    N_orig = keys.shape[0]
    if keys.shape[-1] != D:
        padded = np.zeros((N_orig, D))
        m = min(keys.shape[-1], D)
        padded[:, :m] = keys[:, :m]
        keys = padded
    if values.shape[-1] != D:
        padded_v = np.zeros((values.shape[0], D))
        m = min(values.shape[-1], D)
        padded_v[:, :m] = values[:, :m]
        values = padded_v
    scale    = 1.0 / np.sqrt(D)
    attn_logits = (keys @ queries.T) * scale   # (N, K)
    # softmax over K (slot dim), NOT over N; this is the key decomposition mechanism
    attn    = np.exp(attn_logits - attn_logits.max(axis=-1, keepdims=True))
    attn    = attn / attn.sum(axis=-1, keepdims=True)   # (N, K); paper: A_t
    # normalizer Z_t; paper eq. (1)
    z       = attn.sum(axis=0, keepdims=True) + 1e-8    # (1, K)
    updates = (attn.T @ values) / z.T                   # (K, D); paper: U_t
    return updates, attn


def corrector_step(
    slots:     SlotSet,
    features:  np.ndarray,   # (N, ENC_DIM); encoder output
) -> SlotSet:
    """
    Corrector: update slots with visual evidence for the current frame; paper §2.
    In practice uses GRU after the attention aggregation; stub here.
    """
    q = slots.slots   # (K, SLOT_DIM)
    k = features      # (N, ENC_DIM)
    v = features
    updates, _attn = slot_attention(q, k, v)
    # GRU update: ŝ^k_t = GRU(u^k_t, s^k_t)
    new_slots = slots.slots + updates  # simplified; real impl uses GRU
    return SlotSet(slots=new_slots)


# ── Predictor: Transformer transition model ────────────────────────────────────
# §2 'Predictor': Transformer encoder (multi-head self-attention) over slots models
# temporal dynamics and inter-object interactions while preserving permutation equivariance.
# Paper eq. (2): S_{t+1} = LN(MLP(S̃_t) + S̃_t), S̃_t = LN(MHSA(Ŝ_t) + Ŝ_t)

def predictor_step(corrected_slots: SlotSet) -> SlotSet:
    """
    Predictor: Transformer self-attention over slots; paper §2 eq. (2).
    Models object dynamics and pairwise interactions; output initializes corrector at t+1.
    """
    # stub: in practice this is multi-head self-attention + feed-forward + LayerNorm
    return SlotSet(slots=corrected_slots.slots)  # placeholder


# ── SAVi recurrent architecture ────────────────────────────────────────────────
# §2, Figure 1: The SAVi Processor repeats corrector → predictor for each frame.
# Inspired by predictor-corrector ODE integration (paper §2 intro).

class SAViProcessor:
    """
    Slot Attention for Video (SAVi) main loop; paper §2.
    For each frame t: (1) correct slots using frame, (2) predict next-step slots.
    """
    def __init__(self) -> None:
        self.encoder = FrameEncoder()

    def process_video(
        self,
        frames:     list[np.ndarray],   # T × (H, W, 3) frames
        init_slots: SlotSet,
    ) -> list[SlotSet]:
        """
        Roll SAVi over a video sequence; paper §2.
        Returns per-frame corrected slots S_t for each t.
        """
        slots = init_slots
        all_corrected: list[SlotSet] = []
        for frame in frames:
            features  = self.encoder.encode(frame)   # (N, ENC_DIM)
            corrected = corrector_step(slots, features)
            all_corrected.append(corrected)
            slots     = predictor_step(corrected)    # feeds into next time step
        return all_corrected


# ── Spatial Broadcast Decoder ─────────────────────────────────────────────────
# §2 'Decoder': Each slot is decoded independently via Spatial Broadcast Decoder
# (Watters et al., 2019) into a per-slot image prediction + alpha mask.
# Alpha masks are softmax-normalized across slots; used for weighted composition.
# Paper eq. (3): y_t = Σ_k m^k_t ⊙ y^k_t, m_t = softmax_K(m̂^k_t)

class PerSlotDecoding(NamedTuple):
    rgb_pred:   np.ndarray   # (H, W, 3); paper: y^k_t
    alpha_logit: np.ndarray  # (H, W, 1); paper: m̂^k_t (before softmax)

def spatial_broadcast_decoder(slot: np.ndarray, h: int, w: int) -> PerSlotDecoding:
    """
    Broadcast slot vector to each pixel position, then decode; paper §2 'Decoder'.
    Returns per-slot optical flow prediction and alpha mask.
    """
    return PerSlotDecoding(
        rgb_pred    = np.zeros((h, w, 3)),
        alpha_logit = np.zeros((h, w, 1)),
    )

def compose_slots(decodings: list[PerSlotDecoding]) -> np.ndarray:
    """
    Weighted composition of per-slot predictions; paper §2 eq. (3).
    Softmax over slots gives alpha masks that sum to 1 at each pixel.
    """
    k = len(decodings)
    h, w, _ = decodings[0].rgb_pred.shape
    alpha_logits = np.stack([d.alpha_logit[:, :, 0] for d in decodings], axis=-1)  # (H, W, K)
    alphas       = np.exp(alpha_logits) / np.exp(alpha_logits).sum(axis=-1, keepdims=True)  # softmax_K
    rgbs         = np.stack([d.rgb_pred for d in decodings], axis=-2)  # (H, W, K, 3)
    return np.array((alphas[:, :, :, None] * rgbs).sum(axis=-2))  # (H, W, 3)


# ── Training objective: optical flow prediction ───────────────────────────────
# §2 'Training': SAVi is trained to predict optical flow (not RGB reconstruction)
# as the self-supervised signal; this gives a strong motion-based grouping cue.
# Loss = pixel-wise squared error between predicted and GT flow; paper eq. (4).

def reconstruction_loss(predicted: np.ndarray, target: np.ndarray) -> float:
    """
    L_rec = Σ_t ||y_t - y^true_t||²; paper §2 eq. (4).
    Summed over time and spatial dimensions, averaged over batch.
    """
    return float(np.mean((predicted - target) ** 2))


# ── Metrics: FG-ARI and mIoU ──────────────────────────────────────────────────
# §3 'Metrics': Two standard segmentation metrics.
# FG-ARI (Adjusted Rand Index on foreground) is permutation-invariant; measures
# clustering agreement between predicted and ground-truth instance masks over entire video.

def adjusted_rand_index(pred_ids: np.ndarray, true_ids: np.ndarray) -> float:
    """
    ARI between two flat label arrays; paper §3.
    Returns value in [-1, 1]; 1 = perfect agreement, 0 = random.
    """
    # stub: real implementation counts contingency table
    return 0.0  # placeholder


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_slot_attention_normalization() -> None:
    # Illustrates key difference from standard cross-attention: softmax over slots
    K, N, D = 5, 16, 32
    queries = np.random.randn(K, D)
    keys    = np.random.randn(N, D)
    values  = np.random.randn(N, D)
    updates, attn = slot_attention(queries, keys, values)
    assert updates.shape == (K, D)
    assert attn.shape    == (N, K)
    # Each row (pixel) sums to 1 across slots — the competition mechanism
    np.testing.assert_allclose(attn.sum(axis=-1), np.ones(N), atol=1e-5)

def test_example_conditional_initialization() -> None:
    # Illustrates center-of-mass conditioning on first frame
    init = SlotInitializer(cue_type=ConditioningType.CENTER_OF_MASS)
    cues: list[np.ndarray | None] = [np.array([0.5, 0.3]), np.array([0.1, 0.8]), None]
    slots = init.initialize(cues)
    assert slots.slots.shape == (NUM_SLOTS, SLOT_DIM)

def test_example_savi_loop() -> None:
    # Illustrates predictor-corrector recurrent processing over a video
    T, H, W = 6, 64, 64
    frames   = [np.random.randn(H, W, 3) for _ in range(T)]
    init_slots = SlotSet(slots=np.random.randn(NUM_SLOTS, SLOT_DIM))
    proc = SAViProcessor()
    outputs = proc.process_video(frames, init_slots)
    assert len(outputs) == T
    assert outputs[0].k == NUM_SLOTS

def test_example_slot_composition() -> None:
    # Illustrates spatial broadcast decoder + alpha-mask composition
    H, W = 64, 64
    decodings = [spatial_broadcast_decoder(np.zeros(SLOT_DIM), H, W) for _ in range(NUM_SLOTS)]
    composed  = compose_slots(decodings)
    assert composed.shape == (H, W, 3)

def test_example_reconstruction_loss() -> None:
    # Illustrates the pixel-wise squared error training objective on optical flow
    H, W = 64, 64
    pred   = np.random.randn(H, W, 3)
    target = np.random.randn(H, W, 3)
    loss   = reconstruction_loss(pred, target)
    assert loss >= 0.0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full CNN architecture details — implementation detail, not the conceptual contribution
# uncovered: multiple Slot Attention iterations per frame — minor variation, adds same GRU update loop
# uncovered: ResNet encoder variant (Table 2 row) — ablation, not the core architecture
# uncovered: quantitative experiments on CATER/MOVi/MOVi++ — evaluation results, not algorithms
# uncovered: optical flow RGB encoding (PWC-Net convention) — color-coding convention, not a model concept
