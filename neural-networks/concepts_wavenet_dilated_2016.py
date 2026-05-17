"""
van den Oord et al. (2016) — "WaveNet: A Generative Model for Raw Audio"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np


# ── Autoregressive factorisation over audio samples ───────────────────────────
# §2 Eq. (1): p(x) = ∏_{t=1}^T p(x_t | x_1, …, x_{t-1})
# Each audio sample x_t is conditioned on all previous samples.
# Challenge: raw audio at 16 kHz → T = 16,000+ samples/second.

@dataclass
class AudioWaveform:
    samples: np.ndarray   # 1-D array, dtype float32 or int16; raw PCM
    sample_rate: int      # e.g. 16000 Hz (paper TTS experiments)


# ── μ-law companding ──────────────────────────────────────────────────────────
# §2.2: compress 16-bit audio (65,536 values) to 256 categorical bins.
# Formula: f(x_t) = sign(x_t) * ln(1 + μ|x_t|) / ln(1 + μ), μ=255.
# Non-linear: allocates more bins to low-amplitude regions (perceptually motivated).
# Paper: "significantly better reconstruction than a simple linear quantization scheme."

MU = 255   # μ = 255; paper §2.2

def mu_law_encode(x: np.ndarray, mu: int = MU) -> np.ndarray:
    """§2.2: compress continuous PCM ∈ (-1, 1) to 256 discrete categories."""
    x_clipped = np.clip(x, -1.0, 1.0)
    numerator  = np.log1p(mu * np.abs(x_clipped))
    denominator = np.log1p(mu)
    result: np.ndarray[Any, np.dtype[Any]] = np.sign(x_clipped) * numerator / denominator
    return result   # ∈ (-1, 1)

def mu_law_quantize(encoded: np.ndarray, mu: int = MU) -> np.ndarray:
    """Map continuous μ-law encoded values to integer bins {0, …, μ}."""
    result: np.ndarray[Any, np.dtype[Any]] = ((encoded + 1.0) / 2.0 * mu + 0.5).astype(np.int32)
    return result   # shift to [0, 255]

def mu_law_decode(quantized: np.ndarray, mu: int = MU) -> np.ndarray:
    """Inverse μ-law: map quantized integer back to continuous amplitude."""
    x_mu = 2.0 * quantized / mu - 1.0
    result: np.ndarray[Any, np.dtype[Any]] = np.sign(x_mu) * (np.exp(np.abs(x_mu) * np.log1p(mu)) - 1.0) / mu
    return result


# ── Causal convolution ────────────────────────────────────────────────────────
# §2.1: "causal convolution" — 1-D convolution where filter only looks at past samples.
# Implemented by shifting output of a standard conv by a few timesteps (padding left).
# At training time: all t computed in parallel (ground truth visible).
# At generation time: sequential — each sample fed back as input for the next.

@dataclass
class CausalConv1d:
    """§2.1: 1-D causal convolution (no future leakage)."""
    in_channels:  int
    out_channels: int
    kernel_size:  int

    def padding_needed(self) -> int:
        """Left-pad by (kernel_size - 1) to ensure causality with causal shift."""
        return self.kernel_size - 1

    def receptive_field(self) -> int:
        """Single causal conv layer sees kernel_size past timesteps."""
        return self.kernel_size


# ── Dilated causal convolution ────────────────────────────────────────────────
# §2.1: "dilated convolution" (also: convolution with holes, à trous) —
#        the filter skips input values with a fixed step (dilation factor d).
# Dilated conv with d=1 is standard convolution.
# Effect: exponentially larger receptive field without more parameters.
# WaveNet schedule: d = 1, 2, 4, …, 512 then repeat.
# One block of 1,2,4,…,512 → receptive field of 1024 timesteps.

@dataclass
class DilatedCausalConv1d:
    """§2.1: dilated causal convolution; kernel spans d*(k-1)+1 timesteps."""
    in_channels:  int
    out_channels: int
    kernel_size:  int
    dilation:     int   # d — dilation factor; doubles each layer

    def effective_kernel_size(self) -> int:
        """Number of timesteps covered by this dilated filter."""
        return self.dilation * (self.kernel_size - 1) + 1

    def receptive_field(self) -> int:
        """Single dilated layer contributes this many timesteps of context."""
        return self.effective_kernel_size()


def wavenet_dilation_schedule(n_blocks: int = 3, dilation_depth: int = 10) -> list[int]:
    """
    §2.1: WaveNet uses repeated blocks of exponentially increasing dilations.
    Default: 1,2,4,…,512 repeated 3 times → total receptive field ~3×1024.
    """
    block = [2 ** i for i in range(dilation_depth)]   # 1,2,4,…,512
    return block * n_blocks


def total_receptive_field(dilations: list[int], kernel_size: int = 2) -> int:
    """
    §2.1: compute total receptive field for a stack of dilated causal convs.
    Formula: 1 + Σ_d (kernel_size - 1) * d = 1 + (kernel_size-1)*Σd.
    """
    return 1 + (kernel_size - 1) * sum(dilations)


# ── Gated activation unit (shared with Gated PixelCNN) ───────────────────────
# §2.3 Eq. (2): z = tanh(W_{f,k} * x) ⊙ σ(W_{g,k} * x)
# Same gating mechanism as Gated PixelCNN (paper §2.3 cites it).
# Outperforms ReLU for audio modelling (paper §2.3).

def gated_activation(
    filter_part: np.ndarray,   # W_{f,k} * x (+ optional conditioning bias)
    gate_part:   np.ndarray,   # W_{g,k} * x (+ optional conditioning bias)
) -> np.ndarray:
    """§2.3: gated activation; operates pointwise over (batch, channels, time)."""
    result: np.ndarray[Any, np.dtype[Any]] = np.tanh(filter_part) * (1.0 / (1.0 + np.exp(-gate_part)))
    return result   # tanh ⊙ sigmoid


# ── Residual and skip connections ─────────────────────────────────────────────
# §2.4: each dilated conv block uses both:
#   residual: output + input (added before passing to next layer)
#   skip:     output accumulated across all layers → final 1×1 conv → softmax
# Both help with convergence; skip connections aggregate multi-scale features.

@dataclass
class WaveNetBlock:
    """§2.4 / Fig. 4: one residual block in WaveNet."""
    channels:  int
    dilation:  int
    kernel_size: int = 2   # paper uses kernel_size=2 for 1-D audio

    def forward(
        self,
        x: np.ndarray,      # (batch, channels, T)
        conditioning: np.ndarray | None = None,  # optional global/local h
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (residual_out, skip_out):
          residual_out: x + tanh_gate (added to x for next block)
          skip_out:     tanh_gate (accumulated for final output)
        """
        # dilated causal conv → split into filter + gate halves
        gate = gated_activation(
            filter_part=np.zeros_like(x),   # stub for dilated conv output filter half
            gate_part=np.zeros_like(x),     # stub for dilated conv output gate half
        )
        if conditioning is not None:
            gate = gate + conditioning  # add conditioning bias (global or local)
        residual_out = x + gate    # residual connection (§2.4)
        skip_out     = gate        # skip connection accumulated to final layer
        return residual_out, skip_out


# ── Conditional WaveNet ───────────────────────────────────────────────────────
# §2.5: two conditioning modes.
# Global: h is a single vector (e.g. speaker embedding one-hot → V*h broadcast over time).
# Local:  h_t is a time-series at lower frequency (e.g. linguistic features at 200 Hz).
#         Upsampled to audio rate via transposed convolution, then added as local bias.

@dataclass
class SpeakerConditioning:
    """§2.5 global conditioning: speaker identity as one-hot vector h."""
    n_speakers: int

    def embed(self, speaker_id: int) -> np.ndarray:
        """V_k^T h — project speaker one-hot into model's channel space."""
        one_hot = np.zeros(self.n_speakers)
        one_hot[speaker_id] = 1.0
        return one_hot   # in practice: linear projection to (channels,)


@dataclass
class LocalConditioning:
    """§2.5 local conditioning: linguistic features h_t at lower sample rate."""
    feature_dim: int      # dimension of per-frame linguistic features
    audio_rate:  int      # e.g. 16000 Hz
    feature_rate: int     # e.g. 200 Hz (paper: every 5 ms)

    def upsample_factor(self) -> int:
        return self.audio_rate // self.feature_rate

    def upsample(self, h: np.ndarray) -> np.ndarray:
        """
        §2.5: transposed convolution (learned upsampling) to match audio rate.
        Alternatively: repeat each feature vector upsample_factor times.
        """
        # Naive nearest-neighbour repeat (paper uses learned transposed conv)
        return np.repeat(h, self.upsample_factor(), axis=-1)


# ── Context stack ─────────────────────────────────────────────────────────────
# §2.6: a separate smaller WaveNet processes a long context window and locally
# conditions a larger WaveNet over a shorter window.  Used to extend receptive field
# without proportionally increasing model depth.

@dataclass
class ContextStackConfig:
    """§2.6: smaller WaveNet that provides long-range context conditioning."""
    context_length_ms: int   # how much audio the context stack processes
    units_per_layer:   int   # fewer hidden units than main WaveNet


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mu_law_roundtrip() -> None:
    # §2.2: encode then quantize then decode; reconstruction should be close to original
    original = np.array([0.0, 0.5, -0.5, 0.99, -0.99])
    encoded  = mu_law_encode(original)
    bins     = mu_law_quantize(encoded)
    decoded  = mu_law_decode(bins)
    # Reconstruction error is bounded by bin width; verify shape
    assert decoded.shape == original.shape
    assert np.all(np.abs(decoded) <= 1.0)


def test_example_dilation_schedule() -> None:
    # §2.1: 3 blocks of depth 10 → 30 dilated layers; receptive field = 1 + 29 * 1 * 1024/512 ...
    dilations = wavenet_dilation_schedule(n_blocks=3, dilation_depth=10)
    assert len(dilations) == 30
    assert dilations[:10] == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    assert dilations[10:20] == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def test_example_receptive_field() -> None:
    # §2.1: one block of 1,2,4,…,512 → receptive field = 1 + 1*1023 = 1024
    # kernel_size=2 (WaveNet default): each dilation d contributes (k-1)*d = 1*d
    dilations  = wavenet_dilation_schedule(n_blocks=1, dilation_depth=10)
    rf         = total_receptive_field(dilations, kernel_size=2)
    assert rf == 1024   # matches paper: "each 1,2,…,512 block has receptive field of 1024"


def test_example_gated_activation() -> None:
    # §2.3: tanh(0) * sigmoid(0) = 0 * 0.5 = 0; verify shape preserved
    f = np.zeros((2, 64, 100))   # batch=2, channels=64, T=100
    g = np.zeros((2, 64, 100))
    out = gated_activation(f, g)
    assert out.shape == (2, 64, 100)
    assert np.allclose(out, 0.0)


def test_example_local_upsample() -> None:
    # §2.5: 200 Hz features upsampled to 16000 Hz → factor of 80
    lc = LocalConditioning(feature_dim=40, audio_rate=16000, feature_rate=200)
    assert lc.upsample_factor() == 80
    features = np.random.randn(40, 10)   # 10 feature frames
    upsampled = lc.upsample(features)
    assert upsampled.shape == (40, 800)   # 10 * 80 = 800 audio frames


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: TTS evaluation / MOS scores (§3.2, Tables 1-2) — human listening study
#            results; not modellable as structural code
# uncovered: music generation experiments (§3.3) — qualitative; same architecture
# uncovered: speech recognition adaptation (§3.4) — pooling + non-causal conv at
#            end; minor modification to the generative architecture
# uncovered: statistical parametric vs. concatenative TTS background (Appendix A)
#            — domain context, not generative model architecture
# uncovered: 65,536 → 256 bin reduction alternatives (continuous mixture models) (§2.2)
#            — MCGSM comparison mentioned; baseline, not the contribution
