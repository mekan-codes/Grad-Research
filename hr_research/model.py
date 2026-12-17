"""Compact project HR regressor, attributed CorNET comparator, and pulse baselines.

All learned models infer HR from single-channel PPG, without ECG/IMU inputs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import find_peaks, periodogram
from torch import nn

MODEL_VERSION = "compact-ppg-regressor-v1"
TEMPORAL_MODEL_VERSION = "compact-ppg-gru-attention-v1"
QUALITY_MODEL_VERSION = "compact-ppg-quality-pooling-v1"
CORNET_VERSION = "cornet-hr-common-protocol-v1"
ARCHITECTURES = {"compact": MODEL_VERSION, "cornet": CORNET_VERSION}


def architecture_metadata(name: str, hr_input: str = "crop", hr_backend: str = "cnn") -> dict:
    if name == "compact":
        if hr_backend == "gru":
            if hr_input != "crop":
                raise ValueError("The paper's temporal extension uses accepted crops")
            return {"name": name, "model_version": TEMPORAL_MODEL_VERSION, "published_baseline": False,
                    "architecture": "existing four convolutions, unidirectional GRU(24), masked attention, regression head",
                    "paper_basis": "Section III.7 permits a small GRU and attention when validation supports it",
                    "hr_input": "accepted contiguous crop; abstain if too short"}
        if hr_input == "quality":
            return {"name": name, "model_version": QUALITY_MODEL_VERSION, "published_baseline": False,
                    "control_model_version": MODEL_VERSION, "input": "full 30-second PPG plus detached clean probabilities",
                    "quality": "1 - frozen TinyPPG artifact probability",
                    "pooling": "valid-only receptive-field quality averaging, then quality-weighted feature pooling",
                    "zero_quality": "uniform pooling fallback; flagged, not certified reliable"}
        return {"name": name, "model_version": MODEL_VERSION, "published_baseline": False}
    if name != "cornet":
        raise ValueError(f"Unknown HR architecture: {name}")
    return {"name": name, "model_version": CORNET_VERSION, "published_baseline": True,
            "citation": "Biswas et al., CorNET, IEEE TBioCAS 2019, doi:10.1109/TBCAS.2019.2892297",
            "source": "https://ieeexplore.ieee.org/document/8607019/",
            "architecture_crosscheck": "https://fileserver-az.core.ac.uk/download/348667828.pdf",
            "architecture": "2 x Conv1D(32,40)/BN/ReLU/MaxPool(4)/Dropout(.1), 2 x LSTM(128), Linear(128,1)",
            "implementation": "Independent PyTorch HR-branch reimplementation, not author weights/code",
            "adaptations": [
                "Same prepared 25 Hz inputs as compact; linear interpolation to 125 Hz inside CorNET retains kernel timing, adds no measured information",
                "Common 30-second windows or identical accepted crops replace original 8-second windows",
                "Common bandpass/MinMax, scaled Smooth-L1, AdamW, pretraining, LR trials and early stopping replace original training recipe",
                "Padding excluded from batch normalization/pooling; last valid unidirectional LSTM output selected; no biometric branch",
                "PyTorch LSTM defaults and two-bias parameterization; BN epsilon .001 and running-stat update .01"],
            "original_paper_score_reproduction": False}


class HeartRateCNN(nn.Module):
    """Four convolutions, masked average pooling, and one scalar output.

    Length masks exclude batch padding. Fixed BPM scaling: (BPM - 100) / 40.
    """

    def __init__(self):
        super().__init__()
        self.model_version = MODEL_VERSION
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


class TemporalHeartRateCNN(HeartRateCNN):
    """The report's optional compact GRU/attention extension; PPG input only.

    Convolutions retain their original sample spacing. The forward GRU cannot
    propagate right-padding back into valid states; attention masks that padding.
    """

    def __init__(self):
        super().__init__()
        self.model_version = TEMPORAL_MODEL_VERSION
        self.recurrent = nn.GRU(64, 24, batch_first=True)
        self.attention = nn.Linear(24, 1)
        self.regressor = nn.Sequential(nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None]
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("Expected PPG shaped [batch, samples] or [batch, 1, samples]")
        if lengths is None:
            lengths = torch.full((len(x),), x.shape[-1], dtype=torch.long, device=x.device)
        lengths = lengths.to(device=x.device, dtype=torch.long)
        if lengths.shape != (len(x),) or torch.any(lengths < 16) or torch.any(lengths > x.shape[-1]):
            raise ValueError("Invalid PPG crop lengths")
        mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
        x = torch.where(mask[:, None], x, 0.)
        for convolution in self.convolutions:
            x = F.relu(convolution(x))
            lengths = (lengths + 1) // 2
            mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            x = x * mask[:, None]
        sequence, _ = self.recurrent(x.transpose(1, 2))
        weights = self.attention(sequence).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(-1)
        pooled = (sequence * weights[:, :, None]).sum(1)
        return 100.0 + 40.0 * self.regressor(pooled).squeeze(-1)


class QualityWeightedHR(HeartRateCNN):
    """Full-window HR with frozen-detector quality weights at feature pooling.

    Quality is 1 - artifact probability. Propagate it through each convolution's
    receptive field using valid-only averaging; padding contributes no quality.
    Zero total quality falls back to ordinary pooling, with no reliability claim.
    No learned parameters are added to the compact CNN.
    """

    def __init__(self):
        super().__init__()
        self.model_version = QUALITY_MODEL_VERSION

    def feature_weights(self, quality: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if quality.ndim == 3 and quality.shape[1] == 1:
            quality = quality[:, 0]
        if quality.ndim != 2 or lengths.shape != (len(quality),):
            raise ValueError("Quality must align with each full PPG window")
        lengths = lengths.to(device=quality.device, dtype=torch.long)
        if torch.any(lengths < 16) or torch.any(lengths > quality.shape[-1]):
            raise ValueError("Invalid quality lengths")
        mask = torch.arange(quality.shape[-1], device=quality.device)[None] < lengths[:, None]
        valid = quality[mask]
        if not torch.isfinite(valid).all() or torch.any((valid < 0) | (valid > 1)):
            raise ValueError("Quality must contain finite clean probabilities in [0,1]")
        q = torch.where(mask, quality.detach(), 0.)[:, None]
        for convolution in self.convolutions:
            kernel = q.new_ones((1, 1, convolution.kernel_size[0]))
            counts = F.conv1d(mask[:, None].to(q.dtype), kernel,
                              stride=convolution.stride, padding=convolution.padding)
            q = F.conv1d(q, kernel, stride=convolution.stride,
                         padding=convolution.padding) / counts.clamp_min(1)
            lengths = (lengths + 1) // 2
            mask = torch.arange(q.shape[-1], device=q.device)[None] < lengths[:, None]
            q = q * mask[:, None]
        return q[:, 0]

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None,
                quality: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None]
        if x.ndim != 3 or x.shape[1] != 1 or quality is None:
            raise ValueError("Quality-weighted HR requires aligned PPG and TinyPPG clean probabilities")
        if quality.ndim == 3 and quality.shape[1] == 1:
            quality = quality[:, 0]
        if quality.shape != (len(x), x.shape[-1]):
            raise ValueError("Quality must have the same sample alignment as PPG")
        if lengths is None:
            lengths = torch.full((len(x),), x.shape[-1], dtype=torch.long, device=x.device)
        lengths = lengths.to(device=x.device, dtype=torch.long)
        weights = self.feature_weights(quality.to(device=x.device, dtype=x.dtype), lengths)
        mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
        x = torch.where(mask[:, None], x, 0.)
        for convolution in self.convolutions:
            x = F.relu(convolution(x))
            lengths = (lengths + 1) // 2
            mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            x = x * mask[:, None]
        # When the detector assigns zero clean mass, retain a finite numeric
        # estimate via uniform pooling. The caller records this fallback flag.
        weights = torch.where(weights.sum(-1, keepdim=True) > 0, weights, mask.to(x.dtype))
        pooled = (x * weights[:, None]).sum(-1) / weights.sum(-1, keepdim=True)
        return 100.0 + 40.0 * self.regressor(pooled).squeeze(-1)

    def training_loss(self, x, target_bpm, lengths=None, quality=None):
        predicted = self(x, lengths, quality=quality)
        if target_bpm.shape != predicted.shape:
            raise ValueError("One ECG-derived BPM target is required for each PPG window")
        return F.smooth_l1_loss((predicted - 100) / 40, (target_bpm - 100) / 40, beta=.25)


class CorNET(nn.Module):
    """CorNET HR architecture under this study's declared common protocol.

    The deterministic 25 -> 125 Hz adapter keeps the original 40-sample
    kernels and admits eight-second crops. It does not recover bandwidth.
    See architecture_metadata for attribution and departures from the paper.
    """

    def __init__(self):
        super().__init__()
        self.model_version = CORNET_VERSION
        self.convolutions = nn.ModuleList([nn.Conv1d(1, 32, 40), nn.Conv1d(32, 32, 40)])
        self.normalizations = nn.ModuleList([nn.BatchNorm1d(32, eps=.001, momentum=.01) for _ in range(2)])
        self.dropout = nn.Dropout(.1)
        self.recurrent = nn.LSTM(32, 128, num_layers=2, batch_first=True)
        self.regressor = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim == 3 and x.shape[1] == 1:
            x = x[:, 0]
        if x.ndim != 2:
            raise ValueError("Expected single-channel PPG [batch, samples]")
        if lengths is None:
            lengths = torch.full((len(x),), x.shape[-1], dtype=torch.long, device=x.device)
        lengths = lengths.to(device=x.device, dtype=torch.long)
        if lengths.shape != (len(x),) or torch.any(lengths < 43) or torch.any(lengths > x.shape[-1]):
            raise ValueError("CorNET requires valid PPG crop lengths of at least 43 samples at 25 Hz")
        # Interpolate each unpadded signal independently: batch padding must never
        # influence either resampling boundaries or normalization statistics.
        upsampled = [F.interpolate(row[:int(n)][None, None], size=int(n) * 5,
                                  mode="linear", align_corners=False)[0, 0]
                     for row, n in zip(x, lengths)]
        x = nn.utils.rnn.pad_sequence(upsampled, batch_first=True)[:, None]
        lengths = lengths * 5
        for convolution, normalization in zip(self.convolutions, self.normalizations):
            x = convolution(x)
            lengths = lengths - 39
            mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            valid = normalization(x.transpose(1, 2)[mask])
            normalized = x.new_zeros((len(x), x.shape[-1], 32))
            normalized[mask] = valid
            x = F.max_pool1d(F.relu(normalized.transpose(1, 2)), 4, 4)
            lengths = lengths // 4
            mask = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            x = self.dropout(x) * mask[:, None]
        # A unidirectional LSTM cannot see future padding. Selecting the last
        # valid output is equivalent to packed states, and enables the fast
        # dense recurrent kernels on CPU as well as GPU.
        sequence, _ = self.recurrent(x.transpose(1, 2))
        last = sequence[torch.arange(len(x), device=x.device), lengths - 1]
        return 100.0 + 40.0 * self.regressor(last).squeeze(-1)

    # Both architectures optimize the identical scaled regression objective.
    training_loss = HeartRateCNN.training_loss


def make_hr_model(version: str = MODEL_VERSION, fs: int = 25) -> nn.Module:
    if version == MODEL_VERSION:
        return HeartRateCNN()
    if version == TEMPORAL_MODEL_VERSION:
        return TemporalHeartRateCNN()
    if version == QUALITY_MODEL_VERSION and fs == 25:
        return QualityWeightedHR()
    if version == CORNET_VERSION and fs == 25:
        return CorNET()
    raise ValueError("Checkpoint architecture/sample rate differs; historical HR weights cannot initialize this model")


def spectral_baseline(ppg: np.ndarray, fs: int = 64) -> float:
    """Independent sanity comparator, never an input to the learned regressor."""
    f, power = periodogram(np.asarray(ppg), fs=fs, window="hann",
                           detrend="constant", nfft=max(4096, len(ppg)))
    valid = (f >= 40 / 60) & (f <= 220 / 60)
    return float(f[valid][np.argmax(power[valid])] * 60)


def pulse_peak_baseline(ppg: np.ndarray, fs: int = 25) -> float:
    """Training-free PPG pulse intervals; NaN means no eligible estimate.

    Fixed before held-out evaluation: 40-220 BPM, prominence 15% of window
    range, and at least three eligible intervals. ECG peaks are never inputs.
    """
    x = np.asarray(ppg, np.float64).reshape(-1)
    if fs <= 0 or len(x) < 4 or not np.isfinite(x).all() or np.ptp(x) < 1e-8:
        return float("nan")
    peaks, _ = find_peaks(x, distance=max(1, int(np.ceil(fs * 60 / 220))),
                          prominence=0.15 * np.ptp(x))
    intervals = np.diff(peaks) / fs
    intervals = intervals[(intervals >= 60 / 220) & (intervals <= 60 / 40)]
    # Average intervals before inversion: at 25 Hz a true 120 BPM pulse
    # alternates between 12 and 13 samples; median instantaneous BPM is biased.
    return float(60 / np.mean(intervals)) if len(intervals) >= 3 else float("nan")
