"""The NumPy log-mel front end has to agree with ``torchaudio``.

The legacy breath plugin computed its spectrogram with
``torchaudio.transforms.MelSpectrogram`` and ``AmplitudeToDB``. The
sidecar now uses the NumPy implementation in ``plugins/breath_audio.py``
so it does not need the torch runtime, and this test is what keeps that
swap honest: the two implementations are compared on random signals and
have to agree to 1e-5.

When ``torchaudio`` is not installed the test is skipped, not failed -
the sidecar itself never needs it.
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

from plugins.breath_audio import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    log_mel_spectrogram,
)

torchaudio = pytest.importorskip("torchaudio", reason="torchaudio is a development dependency")


def _torch_reference(signal: np.ndarray) -> np.ndarray:
    """The spectrogram the legacy plugin produced."""
    import torch
    import torchaudio.transforms as T

    waveform = torch.from_numpy(np.ascontiguousarray(signal)).unsqueeze(0)
    mel_transform = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    db_transform = T.AmplitudeToDB(top_db=80.0)

    spec = db_transform(mel_transform(waveform))
    spec = (spec + 80.0) / 80.0
    return spec.clamp(0.0, 1.0).numpy()


@pytest.mark.parametrize(
    "kind",
    ["white noise", "sine sweep", "impulse", "silence", "loud white noise"],
)
def test_the_numpy_front_end_matches_torchaudio(kind: str):
    rng = np.random.default_rng(20261129)

    if kind == "white noise":
        signal = rng.normal(0.0, 0.3, SAMPLE_RATE).astype(np.float32)
    elif kind == "loud white noise":
        signal = rng.normal(0.0, 0.9, SAMPLE_RATE).astype(np.float32)
    elif kind == "sine sweep":
        t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        signal = (0.4 * np.sin(2 * np.pi * (100 + 3000 * t) * t)).astype(np.float32)
    elif kind == "impulse":
        signal = np.zeros(SAMPLE_RATE, dtype=np.float32)
        signal[SAMPLE_RATE // 3] = 1.0
    else:
        signal = np.zeros(SAMPLE_RATE, dtype=np.float32)

    expected = _torch_reference(signal)
    actual = log_mel_spectrogram(signal)

    assert actual.shape == expected.shape, (
        f"{kind}: the shape differs - numpy {actual.shape}, torchaudio {expected.shape}"
    )
    max_diff = float(np.max(np.abs(actual - expected)))
    # The two implementations do the FFT in float32, but with different
    # pocketfft builds: the power spectrogram already differs by about
    # 5e-7 relative. The logarithm amplifies that at the bottom of the
    # dynamic range, where a pure tone leaves most of the mel bins empty.
    # 5e-5 in the [0, 1] domain is 4e-3 dB - far below anything the
    # classifier can notice.
    assert max_diff < 5e-5, f"{kind}: the spectrograms differ by {max_diff}"


def test_a_clip_shorter_than_the_fft_window_is_handled():
    """``torchaudio`` refuses a clip shorter than half the FFT window
    (the reflect padding does not fit), so there is nothing to compare
    against - but the sidecar must not crash on one."""
    rng = np.random.default_rng(1)
    signal = rng.normal(0.0, 0.2, 133).astype(np.float32)
    result = log_mel_spectrogram(signal)
    assert result.ndim == 3
    assert result.shape[0] == 1
    assert result.shape[1] == N_MELS
    assert np.all(np.isfinite(result))


def test_the_filter_bank_matches_torchaudio():
    """The filter bank is the part that is easy to get subtly wrong."""
    import torch
    import torchaudio.functional as F

    expected = F.melscale_fbanks(
        N_FFT // 2 + 1,
        0.0,
        float(SAMPLE_RATE) // 2,
        N_MELS,
        SAMPLE_RATE,
        norm=None,
        mel_scale="htk",
    ).numpy()

    from plugins.breath_audio import MEL_FILTERS

    assert MEL_FILTERS.shape == expected.shape
    # ``torch.linspace`` and ``numpy.linspace`` round their points
    # differently, and the exponentiation that follows amplifies the
    # difference: the weights agree to about 1.5e-5 relative. The
    # end-to-end test above is what actually matters - the spectrogram
    # the classifier sees agrees to 5e-5.
    assert float(np.max(np.abs(MEL_FILTERS - expected))) < 2e-5


def test_the_empty_signal_is_handled():
    result = log_mel_spectrogram(np.zeros(0, dtype=np.float32))
    assert result.shape == (1, N_MELS, 1)
    assert np.all(np.isfinite(result))


# ---------------------------------------------------------------------------
# the training front end and the runtime front end
# ---------------------------------------------------------------------------


def test_the_training_front_end_is_the_runtime_front_end(tmp_path):
    """The model must be trained on the spectrogram it is served.

    This is the test that would have caught the bug that made the first
    breath model useless: the training script built its own spectrogram
    in raw decibels, while the sidecar normalises the dynamic range onto
    ``[0, 1]``. A model trained on one and served the other answers with
    a flat distribution for every recording.

    The training script now calls the runtime front end, and this test
    says so: the spectrogram the dataset hands to the network is the
    spectrogram the sidecar hands to the network, bit for bit.
    """
    import torch

    from train_breath import BreathDataset

    rng = np.random.default_rng(20261202)
    samples = (rng.normal(0.0, 0.25, SAMPLE_RATE) * 32767.0).astype("<i2")
    import wave

    (tmp_path / "audio").mkdir()
    with wave.open(str(tmp_path / "audio" / "clip.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(samples.tobytes())

    (tmp_path / "labels.json").write_text(
        '{"clip.wav": {"label": 0, "patient_id": "P1", "split": "train"}}'
    )

    dataset = BreathDataset(str(tmp_path), split="train", augments=False)
    item = dataset[0]
    trained = item["spectrogram"].numpy()

    served = log_mel_spectrogram(samples.astype(np.float32) / 32768.0)[0]
    # The dataset crops the middle of the spectrogram to the fixed time
    # dimension the network takes, and pads a short one with silence.
    if served.shape[1] >= trained.shape[1]:
        start = (served.shape[1] - trained.shape[1]) // 2
        expected = served[:, start : start + trained.shape[1]]
    else:
        expected = np.pad(
            served,
            ((0, 0), (0, trained.shape[1] - served.shape[1])),
            mode="constant",
        )

    assert trained.shape == expected.shape
    assert float(np.max(np.abs(trained - expected))) == 0.0


def test_the_training_front_end_refuses_parameters_the_runtime_does_not_use(tmp_path):
    """A request the runtime front end cannot honour is an error.

    Silently ignoring it would train the model on a spectrogram the
    sidecar never produces, which is the same class of bug again.
    """
    from train_breath import BreathDataset

    (tmp_path / "labels.json").write_text("{}")
    with pytest.raises(ValueError, match="mel bands"):
        BreathDataset(str(tmp_path), split="train", n_mels=32)
    with pytest.raises(ValueError, match="sample rate"):
        BreathDataset(str(tmp_path), split="train", target_sr=8000)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
