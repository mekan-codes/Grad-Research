"""Project implementation of the report's compact PPG-to-HR CNN.

Standard convolution/regression layers; no novel-architecture claim, external
HR model, pretrained HR weights, spectral estimate, or ECG inference input.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import periodogram
from torch import nn

MODEL_VERSION = "compact-ppg-regressor-v1"


class HeartRateCNN(nn.Module):
    """Four convolutions, masked average pooling, and one scalar output.

    Length masks exclude batch padding. Fixed BPM scaling: (BPM - 100) / 40.
    """

    def __init__(self):
        super().__init__()
        self.convolutions = nn.ModuleList([
            nn.Conv1d(1, 16, 15, stride=2, padding=7),
            nn.Conv1d(16, 32, 9, stride=2, padding=4),
            nn.Conv1d(32, 48, 7, stride=2, padding=3),
            nn.Conv1d(48, 64, 5, stride=2, padding=2),
        ])
        self.regressor = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None, :]
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("Expected PPG shaped [batch, samples] or [batch, 1, samples]")
        if lengths is None:
            lengths = torch.full((len(x),), x.shape[-1], dtype=torch.long, device=x.device)
        lengths = lengths.to(device=x.device, dtype=torch.long)
        if lengths.shape != (len(x),) or torch.any(lengths < 16) or torch.any(lengths > x.shape[-1]):
            raise ValueError("Invalid PPG crop lengths")
        mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
        x = x * mask[:, None]
        for convolution in self.convolutions:
            x = F.relu(convolution(x))
            lengths = (lengths + 1) // 2
            mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            x = x * mask[:, None]
        pooled = x.sum(-1) / lengths[:, None]
        return 100.0 + 40.0 * self.regressor(pooled).squeeze(-1)

    def training_loss(self, x: torch.Tensor, target_bpm: torch.Tensor,
                      lengths: torch.Tensor | None = None) -> torch.Tensor:
        predicted = self(x, lengths)
        if target_bpm.shape != predicted.shape:
            raise ValueError("One ECG-derived BPM target is required for each PPG window")
        return F.smooth_l1_loss((predicted - 100) / 40, (target_bpm - 100) / 40, beta=0.25)


def spectral_baseline(ppg: np.ndarray, fs: int = 64) -> float:
    """Independent sanity comparator, never an input to the learned regressor."""
    f, power = periodogram(np.asarray(ppg), fs=fs, window="hann",
                           detrend="constant", nfft=max(4096, len(ppg)))
    valid = (f >= 40 / 60) & (f <= 220 / 60)
    return float(f[valid][np.argmax(power[valid])] * 60)
