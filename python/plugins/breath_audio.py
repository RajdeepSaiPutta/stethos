"""The log-mel front end of the breath-sound model, in NumPy.

The legacy breath plugin computed its spectrogram with
``torchaudio.transforms.MelSpectrogram`` and ``AmplitudeToDB``. That
pulls the whole torch runtime into the sidecar for the sake of one
matrix multiplication, so the front end is reimplemented here in NumPy.

The reimplementation is **not** an approximation: it follows the
``torchaudio`` source exactly - the HTK mel scale, the triangular filter
bank, the periodic Hann window, the centred STFT with reflect padding
and the ``top_db`` cut-off - and ``tests/test_breath_audio.py`` asserts
that it agrees with ``torchaudio`` to 1e-5 on random signals. If
``torchaudio`` is not installed the test is skipped, not failed.

The public entry point is :func:`log_mel_spectrogram`, which returns the
same ``(1, 64, frames)`` tensor the torch version produced.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Tuple

import numpy as np

__all__ = [
    "SAMPLE_RATE",
    "N_MELS",
    "N_FFT",
    "HOP_LENGTH",
    "TOP_DB",
    "load_audio",
    "resample",
    "log_mel_spectrogram",
]

#: The sample rate the model was trained on.
SAMPLE_RATE = 16_000
#: The number of mel bands.
N_MELS = 64
#: The size of the FFT window.
N_FFT = 400
#: The hop between two frames.
HOP_LENGTH = 160
#: The dynamic range kept by the decibel conversion.
TOP_DB = 80.0
#: The floor of the logarithm, as in ``torchaudio``'s ``AmplitudeToDB``.
AMIN = 1e-10


def _hz_to_mel(freq: float) -> float:
    """HTK mel scale - the default of ``torchaudio``."""
    return 2595.0 * math.log10(1.0 + (freq / 700.0))


def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
    """HTK mel scale, inverted."""
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _mel_filterbank() -> np.ndarray:
    """The ``(n_freqs, n_mels)`` triangular filter bank of ``torchaudio``.

    ``torchaudio`` builds the triangles with
    ``max(0, min(down_slope, up_slope))`` over the frequency points of a
    linearly spaced grid, using the **HTK** mel scale and **no** Slaney
    area normalisation. This is a transcription of
    ``torchaudio.functional.melscale_fbanks``.

    The arithmetic is done in float32, like ``torch``: in float64 the
    filter bank differs from the torch one by about 5e-6, which is
    enough to move the decibel conversion visibly.
    """
    n_freqs = N_FFT // 2 + 1
    all_freqs = np.linspace(0, SAMPLE_RATE // 2, n_freqs, dtype=np.float32)

    m_min = _hz_to_mel(0.0)
    m_max = _hz_to_mel(float(SAMPLE_RATE) // 2)
    m_pts = np.linspace(m_min, m_max, N_MELS + 2, dtype=np.float32)
    f_pts = _mel_to_hz(m_pts).astype(np.float32)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    filters = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    return filters.astype(np.float32)


#: The filter bank, built once.
MEL_FILTERS = _mel_filterbank()


def _hann_window() -> np.ndarray:
    """The periodic Hann window ``torch.hann_window`` produces by default."""
    n = np.arange(N_FFT, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / N_FFT)).astype(np.float32)


#: The analysis window.
HANN_WINDOW = _hann_window()


def _frame(signal: np.ndarray) -> np.ndarray:
    """Split the signal into overlapping frames of ``N_FFT`` samples.

    ``torchaudio`` pads the signal by ``N_FFT // 2`` on both sides with
    reflection (``center=True``, ``pad_mode="reflect"``) and then frames
    it without padding the last frame.
    """
    pad = N_FFT // 2
    padded = np.pad(signal, (pad, pad), mode="reflect") if signal.size > pad else np.pad(
        signal, (pad, pad), mode="constant"
    )
    n_frames = 1 + (padded.size - N_FFT) // HOP_LENGTH
    if n_frames <= 0:
        return np.zeros((0, N_FFT), dtype=np.float32)
    strides = (padded.strides[0] * HOP_LENGTH, padded.strides[0])
    return np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, N_FFT), strides=strides, writeable=False
    ).astype(np.float32)


def _stft_power(signal: np.ndarray) -> np.ndarray:
    """The power spectrogram, ``(n_freqs, n_frames)``."""
    frames = _frame(signal) * HANN_WINDOW[np.newaxis, :]
    spectrum = np.fft.rfft(frames, n=N_FFT, axis=1)
    return (np.abs(spectrum) ** 2).astype(np.float32).T


def load_audio(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 and return ``(samples, sample_rate)``.

    The legacy plugin used ``torchaudio.load``, which reads WAV, FLAC,
    MP3 and Ogg. The sidecar only ever received WAV files (the plugin
    advertises ``audio/wav`` and ``audio/x-wav``), so the reader stays a
    dependency-free WAV reader; anything else is an explicit error
    rather than a silent failure.
    """
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError(f"unsupported audio format: {path.suffix} (only .wav is supported)")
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


def log_mel_spectrogram(samples: np.ndarray) -> np.ndarray:
    """The log-mel spectrogram of a mono signal at :data:`SAMPLE_RATE`.

    Returns a ``(1, N_MELS, frames)`` array, the shape the breath model
    was trained on. The decibel conversion follows
    ``torchaudio.transforms.AmplitudeToDB(top_db=80)`` and the final
    normalisation maps the dynamic range onto ``[0, 1]``.
    """
    signal = np.asarray(samples, dtype=np.float32).ravel()
    if signal.size == 0:
        return np.zeros((1, N_MELS, 1), dtype=np.float32)

    power = _stft_power(signal)
    # (n_freqs, frames) @ (n_freqs, n_mels) -> (n_mels, frames)
    mel = MEL_FILTERS.T @ power

    # torchaudio's AmplitudeToDB with stype="power": multiplier 10,
    # amin 1e-10, db_multiplier log10(max(amin, ref_value)) = 0,
    # top_db 80.
    decibels = 10.0 * np.log10(np.maximum(mel, AMIN))
    cutoff = decibels.max() - TOP_DB
    np.maximum(decibels, cutoff, out=decibels)

    normalised = (decibels + TOP_DB) / TOP_DB
    np.clip(normalised, 0.0, 1.0, out=normalised)
    return normalised[np.newaxis, :, :].astype(np.float32)
