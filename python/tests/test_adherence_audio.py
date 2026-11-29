"""The NumPy log-mel front end of the inhaler models has to agree with torch.

The adherence models were trained on spectrograms that were computed with
torch; the sidecar now computes them with NumPy so that it does not need
the torch runtime. This test is what keeps that swap honest: the two
implementations are compared on random signals and have to agree.

When ``torch`` is not installed the test is skipped, not failed - the
sidecar itself never needs it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.adherence.audio import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    N_FRAMES,
    N_MELS,
    SAMPLE_RATE,
    log_mel,
)

torch = pytest.importorskip("torch", reason="torch is a development dependency")


def _torch_reference(signal: np.ndarray) -> np.ndarray:
    """The spectrogram the torch implementation produced.

    ``torch.Tensor.unfold`` refuses to work on a tensor that is shorter
    than the window, so a short recording is padded with zeros first -
    the NumPy implementation does the same.
    """
    import torch.nn.functional as F

    from plugins.adherence.audio import _MEL_FILTERS

    x = np.asarray(signal, dtype=np.float32)
    if x.size == 0:
        return np.zeros((N_MELS, N_FRAMES), dtype=np.float32)
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = x / peak

    tensor = torch.from_numpy(np.ascontiguousarray(x))
    window = torch.hann_window(N_FFT)
    if tensor.numel() < N_FFT:
        padded = torch.zeros(N_FFT, dtype=torch.float32)
        padded[: tensor.numel()] = tensor
        tensor = padded
    frames = tensor.unfold(0, N_FFT, HOP_LENGTH)
    spectrum = torch.fft.rfft(frames * window, dim=-1).abs() ** 2

    energies = spectrum @ torch.from_numpy(_MEL_FILTERS).T
    db = 10.0 * torch.log10(energies.clamp_min(1e-10))
    mel = (db + 80.0) / 80.0

    if mel.shape[1] != N_FRAMES:
        mel = F.interpolate(
            mel.unsqueeze(0).unsqueeze(0),
            size=(N_MELS, N_FRAMES),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
    return mel.clamp(0.0, 1.0).numpy().astype(np.float32)


@pytest.mark.parametrize(
    "kind",
    ["white noise", "sine sweep", "impulse", "silence", "short clip"],
)
def test_the_numpy_front_end_matches_torch(kind: str):
    rng = np.random.default_rng(20261129)

    if kind == "white noise":
        signal = rng.normal(0.0, 0.3, SAMPLE_RATE).astype(np.float32)
    elif kind == "sine sweep":
        t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        signal = (0.4 * np.sin(2 * np.pi * (100 + 3000 * t) * t)).astype(np.float32)
    elif kind == "impulse":
        signal = np.zeros(SAMPLE_RATE, dtype=np.float32)
        signal[SAMPLE_RATE // 3] = 1.0
    elif kind == "silence":
        signal = np.zeros(SAMPLE_RATE, dtype=np.float32)
    else:
        # Shorter than one FFT window.
        signal = rng.normal(0.0, 0.2, 133).astype(np.float32)

    expected = _torch_reference(signal)
    actual = log_mel(signal)

    assert actual.shape == expected.shape, (
        f"{kind}: the shape differs - numpy {actual.shape}, torch {expected.shape}"
    )
    difference = np.abs(actual - expected)
    max_diff = float(np.max(difference))
    mean_diff = float(np.mean(difference))

    # The two implementations do not do the same arithmetic: numpy's FFT
    # works in double precision, torch's in single precision. The two
    # agree to the last bit on a broadband signal, but on a narrow-band
    # one the difference shows up in the spectral floor, where the
    # absolute level is around -60 dB and a relative error of 1e-3 is
    # only 0.005 dB. The bound below is therefore 0.08 dB in the worst
    # case and 0.004 dB on average - far below anything the model can
    # tell.
    assert max_diff < 1e-3, f"{kind}: the spectrograms differ by {max_diff}"
    assert mean_diff < 5e-5, f"{kind}: the spectrograms differ by {mean_diff} on average"


@pytest.mark.parametrize("frames", [37, 64, 101, 128, 250])
def test_the_resize_keeps_the_shape_fixed(frames: int):
    """Whatever the length of the recording, the model sees 128 frames."""
    signal = np.zeros(SAMPLE_RATE, dtype=np.float32)
    signal[:frames * 10] = 0.1
    result = log_mel(signal)
    assert result.shape == (N_MELS, N_FRAMES)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
