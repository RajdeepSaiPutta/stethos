"""Tests for the WAV reader.

The reader exists because the shipped test recording
``test-data/breath-high-risk.wav`` is a 32-bit **float** WAV, and
Python's :mod:`wave` module refuses it with *"unknown format: 3"*. The
tests hold two things together: the files that used to be read are still
read to the **same sample**, and the files that used to be refused are
read now.
"""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from plugins.audio_io import WavReadError, read_wav

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_pcm(path: Path, samples: np.ndarray, rate: int = 16000, width: int = 2) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(
            (samples * 32767).astype("<i2").tobytes()
            if width == 2
            else samples.tobytes()
        )


def _write_float32(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    """A 32-bit IEEE float WAV - what ``soundfile`` writes by default."""
    payload = samples.astype("<f4").tobytes()
    block_align = 4
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * block_align, block_align, 32)
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def _write_float64(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    payload = samples.astype("<f8").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 8, 8, 64)
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def _write_extensible_float32(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    """A ``WAVE_FORMAT_EXTENSIBLE`` file whose subformat is IEEE float."""
    payload = samples.astype("<f4").tobytes()
    fmt = struct.pack(
        "<HHIIHH", 0xFFFE, 1, rate, rate * 4, 4, 32
    ) + struct.pack("<HHI", 22, 32, 3) + struct.pack("<H", 0x0003) + b"\x00" * 14
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def _write_24bit(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    values = np.clip((samples * 8388607.0).round(), -8388608, 8388607).astype(np.int32)
    payload = np.stack(
        [values & 0xFF, (values >> 8) & 0xFF, (values >> 16) & 0xFF], axis=1
    ).astype(np.uint8).tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 3, 3, 24)
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def _write_8bit(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    # 8-bit PCM is **unsigned** with the zero point at 128.
    values = np.clip((samples * 128.0 + 128.0).round(), 0, 255).astype(np.uint8)
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate, 1, 8)
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", values.size)
        + values.tobytes()
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def _write_stereo_pcm16(path: Path, left: np.ndarray, right: np.ndarray) -> None:
    inter = np.stack([left, right], axis=1).astype("<i2")
    fmt = struct.pack("<HHIIHH", 1, 2, 16000, 16000 * 4, 4, 16)
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", inter.nbytes)
        + inter.tobytes()
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


# -- the files that used to be read ----------------------------------------


def test_a_16_bit_pcm_file_is_read_to_the_same_sample(tmp_path):
    # The numbers of the old reader are the contract: 16-bit samples are
    # divided by 32768, and not by 32767.
    samples = np.linspace(-1.0, 1.0, 1000, dtype=np.float32)
    path = tmp_path / "clip.wav"
    _write_pcm(path, samples)

    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    expected = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0

    data, rate = read_wav(path)
    assert rate == 16000
    assert np.array_equal(data, expected)


def test_the_breath_front_end_and_the_adherence_front_end_agree(tmp_path):
    from plugins.adherence.audio import load_audio as adherence_load
    from plugins.breath_audio import load_audio as breath_load

    samples = np.sin(np.linspace(0, 40, 4096, dtype=np.float32)).astype(np.float32)
    path = tmp_path / "clip.wav"
    _write_pcm(path, samples)

    breath, breath_rate = breath_load(path)
    adherence, adherence_rate = adherence_load(path)
    assert breath_rate == adherence_rate
    assert np.array_equal(breath, adherence)


# -- the files that used to be refused --------------------------------------


def test_a_32_bit_float_file_is_read(tmp_path):
    samples = (np.sin(np.linspace(0, 20, 1000, dtype=np.float32)) * 0.5).astype(np.float32)
    path = tmp_path / "float.wav"
    _write_float32(path, samples)

    data, rate = read_wav(path)
    assert rate == 16000
    assert np.allclose(data, samples, atol=1e-7)
    assert data.dtype == np.float32


def test_a_64_bit_float_file_is_read(tmp_path):
    samples = (np.sin(np.linspace(0, 20, 1000)) * 0.5).astype(np.float64)
    path = tmp_path / "float64.wav"
    _write_float64(path, samples)

    data, _ = read_wav(path)
    assert np.allclose(data, samples.astype(np.float32), atol=1e-7)


def test_an_extensible_float_file_is_read(tmp_path):
    samples = (np.sin(np.linspace(0, 20, 1000, dtype=np.float32)) * 0.5).astype(np.float32)
    path = tmp_path / "extensible.wav"
    _write_extensible_float32(path, samples)

    data, _ = read_wav(path)
    assert np.allclose(data, samples, atol=1e-7)


def test_a_24_bit_pcm_file_is_read(tmp_path):
    samples = np.linspace(-0.9, 0.9, 1000, dtype=np.float32)
    path = tmp_path / "24bit.wav"
    _write_24bit(path, samples)

    data, _ = read_wav(path)
    # 24-bit has a resolution of 1/8388608, so the round trip is exact
    # to well under a step (the writer scales by 2**23-1 and the reader
    # by 2**23, so there is one step of scale difference on top of the
    # rounding).
    assert np.abs(data - samples).max() < 2.0 / 8388608.0


def test_an_8_bit_pcm_file_is_read(tmp_path):
    # The range stops short of the full scale: 8-bit PCM runs from -1 to
    # 127/128, so +1.0 is not representable.
    samples = np.linspace(-0.98, 0.98, 1000, dtype=np.float32)
    path = tmp_path / "8bit.wav"
    _write_8bit(path, samples)

    data, _ = read_wav(path)
    # 8-bit PCM is unsigned with the zero point at 128, so the
    # resolution is 1/128.
    assert np.abs(data - samples).max() < 1.0 / 128.0


def test_a_stereo_file_is_the_mean_of_its_channels(tmp_path):
    left = np.linspace(-1.0, 1.0, 100, dtype=np.float32)
    right = np.linspace(1.0, -1.0, 100, dtype=np.float32)
    path = tmp_path / "stereo.wav"
    _write_stereo_pcm16(path, left, right)

    data, _ = read_wav(path)
    expected = (
        np.stack([left, right], axis=1).astype("<i2").astype(np.float32) / 32768.0
    ).mean(axis=1)
    assert np.array_equal(data, expected)


# -- the file the app ships -----------------------------------------------


def test_the_shipped_high_risk_breath_recording_is_read():
    # This file is a 32-bit float WAV, and the sidecar used to refuse it
    # with "unknown format: 3" - the app shipped a test file it could
    # not open.
    path = REPO_ROOT / "test-data" / "breath-high-risk.wav"
    assert path.exists(), path

    data, rate = read_wav(path)
    assert rate == 16000
    assert data.size == 96000
    assert data.dtype == np.float32
    assert np.isfinite(data).all()
    assert data.max() > 0.1


def test_the_shipped_high_risk_recording_reaches_the_breath_model():
    from plugins.breath_audio import load_audio

    path = REPO_ROOT / "test-data" / "breath-high-risk.wav"
    data, rate = load_audio(path)
    assert rate == 16000
    assert data.size == 96000


# -- what it says when it cannot read a file --------------------------------


def test_a_file_that_is_not_a_wav_says_so(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("this is not a recording", encoding="utf-8")

    with pytest.raises(WavReadError) as error:
        read_wav(path)
    assert "not a RIFF file" in str(error.value)


def test_a_compressed_wav_says_what_is_supported(tmp_path):
    path = tmp_path / "compressed.wav"
    fmt = struct.pack("<HHIIHH", 0x0011, 1, 16000, 16000, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", 0)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)

    with pytest.raises(WavReadError) as error:
        read_wav(path)
    message = str(error.value)
    assert "unsupported WAV format" in message
    assert "IEEE float" in message


def test_a_wav_without_a_data_chunk_says_so(tmp_path):
    path = tmp_path / "empty.wav"
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 16000, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)

    with pytest.raises(WavReadError) as error:
        read_wav(path)
    assert "no 'data' chunk" in str(error.value)
