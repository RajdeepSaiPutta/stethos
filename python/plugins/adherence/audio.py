"""Audio front end shared by the inhaler adherence models.

Training and inference have to agree bit for bit, so every step lives here
and both the corpus builder (``scripts/prepare_adherence.py``) and the
sidecar plugin call the same functions.

Two representations are produced from a recording:

``log_mel``
    A 64 x 128 log-mel spectrogram used by the **event** model. It answers
    "what is happening now" - the click of the inhaler being actuated, an
    inhalation or an exhalation.

``envelope_features``
    A 65-dimensional vector used by the **technique** model: the logarithm
    of the acoustic envelope peak plus the normalised envelope shape. The
    envelope peak is the quantity the published audio-based flow estimation
    method relates to the peak inspiratory flow (Taylor et al., PLOS ONE
    2018); the shape is included so the network can correct the simple
    power law when the inhalation profile is atypical.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Tuple

import numpy as np

__all__ = [
    "SAMPLE_RATE",
    "N_MELS",
    "N_FRAMES",
    "WINDOW_SECONDS",
    "load_audio",
    "resample",
    "log_mel",
    "amplitude_envelope",
    "envelope_features",
    "resample_curve",
]

SAMPLE_RATE = 16_000
N_MELS = 64
N_FRAMES = 128
WINDOW_SECONDS = 2.0
N_FFT = 400
HOP_LENGTH = 160

#: Low-pass corner of the acoustic envelope, as in the reference method.
ENVELOPE_CUTOFF_HZ = 4.0
#: Moving-average window of the envelope, in seconds.
ENVELOPE_SMOOTH_SECONDS = 0.05


def load_audio(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 and return ``(samples, sample_rate)``."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            raw = handle.readframes(handle.getnframes())
        if width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 1:
            data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        elif width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported WAV sample width: {width} bytes")
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return data.astype(np.float32), int(rate)
    raise ValueError(f"unsupported audio format: {path.suffix}")


def resample(samples: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Resample a mono signal with a polyphase filter."""
    if source_rate == target_rate:
        return samples.astype(np.float32)
    from scipy.signal import resample_poly
    from math import gcd

    divisor = gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    return resample_poly(samples, up, down).astype(np.float32)


def _mel_filterbank() -> np.ndarray:
    """A 64 x 201 slaney-style mel filterbank (no extra dependencies)."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_bins = N_FFT // 2 + 1
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, n_bins)
    mel_points = np.linspace(hz_to_mel(50.0), hz_to_mel(7600.0), N_MELS + 2)
    hz_points = mel_to_hz(mel_points)
    filters = np.zeros((N_MELS, n_bins), dtype=np.float32)
    for m in range(N_MELS):
        left, centre, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        lower = (fft_freqs - left) / max(centre - left, 1e-6)
        upper = (right - fft_freqs) / max(right - centre, 1e-6)
        weights = np.minimum(lower, upper)
        weights[weights < 0.0] = 0.0
        filters[m] = weights
        # Slaney normalisation keeps the filter area constant.
        enorm = 2.0 / max(hz_points[m + 2] - hz_points[m], 1e-6)
        filters[m] *= enorm
    return filters


_MEL_FILTERS = _mel_filterbank()


def log_mel(samples: np.ndarray) -> np.ndarray:
    """A ``(64, 128)`` log-mel spectrogram of a mono signal.

    The signal is expected to be at :data:`SAMPLE_RATE`. The amplitude is
    normalised by the peak of the whole signal, the power spectrum is
    converted to decibels and mapped into ``[0, 1]``.
    """
    import torch
    import torch.nn.functional as F

    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return np.zeros((N_MELS, N_FRAMES), dtype=np.float32)
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = x / peak

    tensor = torch.from_numpy(np.ascontiguousarray(x))
    window = torch.hann_window(N_FFT)
    frames = tensor.unfold(0, N_FFT, HOP_LENGTH)
    if frames.shape[0] == 0:
        padded = torch.zeros(N_FFT, dtype=torch.float32)
        spectrum = torch.fft.rfft(padded * window).abs() ** 2
    else:
        spectrum = torch.fft.rfft(frames * window, dim=-1).abs() ** 2

    energies = spectrum @ torch.from_numpy(_MEL_FILTERS).T
    db = 10.0 * torch.log10(energies.clamp_min(1e-10))
    mel = (db + 80.0) / 80.0

    # Collapse the time axis onto a fixed number of frames so that every
    # sample has the same shape regardless of the recording length.
    if mel.shape[1] != N_FRAMES:
        mel = F.interpolate(
            mel.unsqueeze(0).unsqueeze(0),
            size=(N_MELS, N_FRAMES),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
    return mel.clamp(0.0, 1.0).numpy().astype(np.float32)


def amplitude_envelope(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """The acoustic amplitude envelope: ``|x|`` low-passed below 4 Hz.

    This is the signal the reference flow-estimation method uses; its peak
    tracks the peak inspiratory flow of the inhalation.
    """
    from scipy.signal import butter, filtfilt

    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    envelope = np.abs(x)
    if envelope.size >= 16:
        nyquist = sample_rate / 2.0
        cutoff = min(ENVELOPE_CUTOFF_HZ, nyquist * 0.9)
        b, a = butter(4, cutoff / nyquist, btype="low")
        envelope = filtfilt(b, a, envelope)
    window = max(1, int(round(ENVELOPE_SMOOTH_SECONDS * sample_rate)))
    if envelope.size >= window:
        kernel = np.ones(window, dtype=np.float32) / float(window)
        envelope = np.convolve(envelope, kernel, mode="same")
    return envelope.astype(np.float32)


def resample_curve(values: np.ndarray, points: int = 64) -> np.ndarray:
    """Resample a 1-D signal onto ``points`` samples of the unit interval."""
    values = np.asarray(values, dtype=np.float32).ravel()
    if values.size == 0:
        return np.zeros(points, dtype=np.float32)
    if values.size == 1:
        return np.full(points, values[0], dtype=np.float32)
    source = np.linspace(0.0, 1.0, values.size)
    target = np.linspace(0.0, 1.0, points)
    return np.interp(target, source, values).astype(np.float32)


def envelope_features(envelope: np.ndarray) -> np.ndarray:
    """The 65-dimensional technique input: ``[log(peak), shape(64)]``."""
    envelope = np.asarray(envelope, dtype=np.float32).ravel()
    peak = float(envelope.max()) if envelope.size else 0.0
    log_peak = float(np.log(max(peak, 1e-8)))
    shape = resample_curve(envelope, 64)
    if peak > 1e-8:
        shape = shape / peak
    return np.concatenate([[log_peak], shape]).astype(np.float32)
