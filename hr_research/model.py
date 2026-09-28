"""Original project HR estimator; TinyPPG is a separate cited artifact stage."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import periodogram
from torch import nn


class PulseBlock(nn.Module):
    """Two pulse scales, a learned gate, and a residual temporal path."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.short = nn.Conv1d(channels, channels, 7, padding=3*dilation,
                               dilation=dilation, groups=channels, bias=False)
        self.long = nn.Conv1d(channels, channels, 19, padding=9*dilation,
                              dilation=dilation, groups=channels, bias=False)
        self.gate = nn.Conv1d(channels, channels, 1)
        self.mix = nn.Sequential(nn.Conv1d(channels, channels, 1, bias=False),
                                 nn.GroupNorm(8, channels), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        choice = torch.sigmoid(self.gate(x))
        return x + self.mix(choice * self.short(x) + (1-choice) * self.long(x))


class HeartRateCNN(nn.Module):
    """PPG-only learned pulse encoder with no analytic HR estimate in its output.

    Standard convolutions and attention are building blocks. The architecture,
    implementation, training weights, and evaluation are this project's own.
    It accepts full windows and variable-length clean crops at a fixed sample rate.
    """

    def __init__(self, minimum_bpm: int = 40, maximum_bpm: int = 200):
        super().__init__()
        self.register_buffer("bpm_bins", torch.arange(minimum_bpm, maximum_bpm + 1,
                                                       dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=2, padding=7, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            PulseBlock(32, 1),
            nn.Conv1d(32, 48, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 48), nn.GELU(),
            PulseBlock(48, 2),
            nn.Conv1d(48, 64, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            PulseBlock(64, 4), PulseBlock(64, 8),
        )
        self.attention = nn.Conv1d(64, 1, 1)
        self.head = nn.Sequential(nn.Linear(128, 96), nn.GELU(),
                                  nn.Linear(96, len(self.bpm_bins)))
        # Broad prior, never an estimate calculated from the PPG input.
        with torch.no_grad():
            self.head[-1].bias.copy_(-0.5 * ((self.bpm_bins - 90) / 35).square())

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None, :]
        features = self.encoder(x)
        weights = torch.softmax(self.attention(features), dim=-1)
        pooled = torch.cat(((features * weights).sum(-1), features.mean(-1)), dim=1)
        return self.head(pooled)

    def bpm_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        distribution = torch.softmax(logits, dim=-1)
        return (distribution * self.bpm_bins).sum(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bpm_from_logits(self.logits(x))

    def training_loss(self, x: torch.Tensor, target_bpm: torch.Tensor) -> torch.Tensor:
        logits = self.logits(x)
        predicted = self.bpm_from_logits(logits)
        target_distribution = torch.softmax(
            -0.5 * ((self.bpm_bins[None] - target_bpm[:, None]) / 3.0).square(), dim=-1)
        class_loss = -(target_distribution * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        return F.smooth_l1_loss(predicted, target_bpm, beta=10.0) + 2.0 * class_loss


def spectral_baseline(ppg: np.ndarray, fs: int = 64) -> float:
    """Independent, non-neural comparator; never called by HeartRateCNN."""
    f, power = periodogram(np.asarray(ppg), fs=fs, window="hann",
                           detrend="constant", nfft=4096)
    valid = (f >= 40 / 60) & (f <= 200 / 60)
    return float(f[valid][np.argmax(power[valid])] * 60)
