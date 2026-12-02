"""A WAV reader for the front ends.

Python's :mod:`wave` module reads the PCM WAV files (format tag 1) and
nothing else. A 32-bit **IEEE float** recording - what ``soundfile``
writes by default, what Audacity writes when "32-bit float" is chosen,
what a USB stethoscope writes and what ``test-data/breath-high-risk.wav``
is - raises ``wave.Error: unknown format: 3``, a message that means
nothing to the clinician who dropped the file.

So the reader lives here, and it reads the formats a recording actually
arrives in:

* PCM integer, 8, 16, 24 and 32 bits (tag 1);
* IEEE float, 32 and 64 bits (tag 3);
* ``WAVE_FORMAT_EXTENSIBLE`` (tag 0xFFFE) whose real subformat is one
  of the two above.

Everything else is an explicit error that says what was found and what
is supported - never a silent zero.

The numbers of the PCM paths are exactly the ones the previous reader
produced (16-bit divided by 32768, 32-bit by 2147483648), so a file
that used to be read is still read to the same sample.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Tuple

import numpy as np

__all__ = ["read_wav", "WAV_FORMATS"]

#: The format tags of the RIFF WAVE specification.
WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE

#: What the reader supports, in the words of the specification.
WAV_FORMATS = {
    WAVE_FORMAT_PCM: "PCM integer",
    WAVE_FORMAT_IEEE_FLOAT: "IEEE float",
    WAVE_FORMAT_EXTENSIBLE: "extensible",
}


class WavReadError(ValueError):
    """The file is not a WAV file this reader can decode."""


def _read_chunks(raw: bytes) -> Tuple[dict, bytes]:
    """Split a RIFF file into its chunks.

    Returns the ``fmt `` payload and the ``data`` payload. The two are
    read separately because a file may hold the chunks in either order.
    """
    if len(raw) < 12:
        raise WavReadError("the file is too short to be a WAV file")
    if raw[0:4] not in (b"RIFF", b"RIFX"):
        raise WavReadError(
            f"not a RIFF file: the file starts with {raw[0:4]!r} instead of 'RIFF'"
        )
    if raw[8:12] != b"WAVE":
        raise WavReadError(
            f"not a WAV file: the RIFF form is {raw[8:12]!r} instead of 'WAVE'"
        )

    fmt: bytes | None = None
    data: bytes | None = None
    offset = 12
    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        (size,) = struct.unpack("<I", raw[offset + 4 : offset + 8])
        start = offset + 8
        end = start + size
        if end > len(raw):
            # A truncated file: take what is there and let the decoder
            # complain about the length if it matters.
            end = len(raw)
        payload = raw[start:end]
        if chunk_id == b"fmt ":
            fmt = payload
        elif chunk_id == b"data":
            data = payload
        offset = end + (size & 1)  # chunks are padded to an even length

    if fmt is None:
        raise WavReadError("the WAV file has no 'fmt ' chunk - it is not a recording")
    if data is None:
        raise WavReadError("the WAV file has no 'data' chunk - it holds no samples")
    return {"fmt": fmt}, data


def _parse_format(fmt: bytes) -> Tuple[int, int, int, int]:
    """Return ``(format_tag, channels, sample_rate, bits_per_sample)``."""
    if len(fmt) < 16:
        raise WavReadError(
            f"the 'fmt ' chunk is {len(fmt)} bytes long - a WAV format chunk is 16"
        )
    tag, channels, rate, _byte_rate, _align, bits = struct.unpack("<HHIIHH", fmt[:16])

    if tag == WAVE_FORMAT_EXTENSIBLE:
        if len(fmt) < 40:
            raise WavReadError(
                "the WAV file is 'extensible' but its format chunk is too short"
            )
        # The first two bytes of the subformat GUID are the real tag.
        (tag,) = struct.unpack("<H", fmt[24:26])

    if channels < 1:
        raise WavReadError(f"the WAV file claims {channels} channels")
    if rate < 1:
        raise WavReadError(f"the WAV file claims a sample rate of {rate} Hz")
    return tag, channels, rate, bits


def _decode(data: bytes, tag: int, bits: int) -> np.ndarray:
    """Decode the samples of one channel set into float32 in ``[-1, 1]``."""
    if tag == WAVE_FORMAT_IEEE_FLOAT:
        if bits == 32:
            return np.frombuffer(data, dtype="<f4").astype(np.float32)
        if bits == 64:
            return np.frombuffer(data, dtype="<f8").astype(np.float32)
        raise WavReadError(
            f"unsupported IEEE float sample width: {bits} bits"
            " (32 and 64 bits are supported)"
        )

    if tag == WAVE_FORMAT_PCM:
        if bits == 8:
            # 8-bit PCM is **unsigned** in the specification.
            return np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        if bits == 16:
            return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        if bits == 24:
            raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
            value = (
                raw[:, 0].astype(np.int32)
                | (raw[:, 1].astype(np.int32) << 8)
                | (raw[:, 2].astype(np.int32) << 16)
            )
            # Sign-extend the 24-bit value into a 32-bit one.
            value = np.where(value >= 1 << 23, value - (1 << 24), value)
            return value.astype(np.float32) / 8388608.0
        if bits == 32:
            return np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
        raise WavReadError(
            f"unsupported PCM sample width: {bits} bits"
            " (8, 16, 24 and 32 bits are supported)"
        )

    known = WAV_FORMATS.get(tag, f"tag {tag}")
    raise WavReadError(
        f"unsupported WAV format: {known}. The supported formats are PCM integer"
        " (8, 16, 24 and 32 bits), IEEE float (32 and 64 bits) and extensible"
        " files whose subformat is one of those."
    )


def read_wav(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 and return ``(samples, sample_rate)``.

    The samples of a multi-channel file are the mean of the channels,
    which is what the front ends have always been fed.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise WavReadError(f"cannot read the audio file: {error}") from error

    chunks, data = _read_chunks(raw)
    tag, channels, rate, bits = _parse_format(chunks["fmt"])

    # A frame is complete only if every channel has its samples.
    frame_bytes = max(1, channels * max(1, bits // 8))
    usable = len(data) - (len(data) % frame_bytes)
    samples = _decode(data[:usable], tag, bits)

    if channels > 1:
        samples = samples[: (len(samples) // channels) * channels]
        samples = samples.reshape(-1, channels).mean(axis=1)

    return samples.astype(np.float32), int(rate)
