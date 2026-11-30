"""Live capture from a spirometer.

The workstation can take its input from a spirometer that is plugged
into the machine, instead of from numbers that somebody types in.  The
sidecar owns the serial port - it is a local process, it is already
running, and it can speak every serial port the three desktop platforms
have - and hands the samples to the front end over **server-sent
events**.

The protocol a device has to speak is deliberately small, because
spirometers are not a standardised thing: they are a dozen different
USB boxes with a dozen different text formats.  The device writes one
sample per line, and the line has to contain the flow:

    0.012,-4.83          <- the timestamp in seconds and the flow in L/s
    -4.83                <- the flow alone, one line per sample

The flow is the **n-th number of the line** (``column``, zero based), or
the number a regular expression picks out (``pattern``, with a named
group ``flow`` and optionally ``time``).  ``scale`` converts the unit
of the device into litres per second, so a box that reports millilitres
per second is used with ``scale = 0.001``.

A capture that is started on the port ``demo`` does not read any
hardware: it plays a synthetic forced expiration, so the workstation can
be tried out - and tested - without a spirometer on the desk.  It says
so in every sample it sends.
"""

from __future__ import annotations

import logging
import math
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

__all__ = [
    "SpirometerCapture",
    "CaptureSettings",
    "parse_sample",
    "probe_device",
    "DEMO_PORT",
    "DEFAULT_BAUD",
    "DEFAULT_SAMPLE_RATE",
]

#: The port name that plays a synthetic signal instead of reading one.
DEMO_PORT = "demo"

#: The default baud rate. Most USB spirometers use 9600 or 115200; the
#: setting is in the request, because there is no way to guess it.
DEFAULT_BAUD = 9600

#: The sampling rate the standard asks for, in samples per second.
DEFAULT_SAMPLE_RATE = 100.0


@dataclass
class CaptureSettings:
    """How to read the device."""

    port: str = DEMO_PORT
    baud: int = DEFAULT_BAUD
    #: The index of the flow in the line.  When it is not set, a line
    #: with two numbers is read as "timestamp, flow" and a line with one
    #: number as the flow alone.
    column: Optional[int] = None
    #: A regular expression with a named group ``flow`` (and optionally
    #: ``time``).  When it is set, it wins over the column.
    pattern: Optional[str] = None
    #: The factor that brings the value of the device into L/s.
    scale: float = 1.0
    #: The sampling rate, used when the device sends no timestamps.
    sample_rate: float = DEFAULT_SAMPLE_RATE
    #: A name for the device, shown in the workstation.
    label: str = ""

    def compiled_pattern(self) -> Optional[re.Pattern]:
        if not self.pattern:
            return None
        try:
            return re.compile(self.pattern)
        except re.error as error:
            raise ValueError(f"the sample pattern is not a valid regular expression: {error}")


def parse_sample(
    line: str,
    settings: CaptureSettings,
    fallback_time: float,
) -> Optional[Dict[str, float]]:
    """One line of the device output into one sample.

    Returns ``None`` for a line that carries no flow - the device says
    things on the same line as the samples (a header, a status), and
    those lines are simply skipped.
    """
    text = line.strip()
    if not text:
        return None

    pattern = settings.compiled_pattern()
    if pattern is not None:
        match = pattern.search(text)
        if match is None:
            return None
        groups = match.groupdict()
        raw_flow = groups.get("flow")
        raw_time = groups.get("time")
        if raw_flow is None:
            return None
        try:
            flow = float(raw_flow) * settings.scale
            timestamp = float(raw_time) if raw_time is not None else fallback_time
        except ValueError:
            return None
        return {"t": timestamp, "flow": flow}

    numbers: List[float] = []
    for token in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text):
        try:
            numbers.append(float(token))
        except ValueError:
            continue
    if not numbers:
        return None

    column = settings.column
    if column is None:
        # The common shape of a device line: one number is the flow, two
        # numbers are the timestamp and the flow.
        if len(numbers) == 1:
            return {"t": fallback_time, "flow": numbers[0] * settings.scale}
        return {"t": numbers[0], "flow": numbers[1] * settings.scale}

    if len(numbers) <= column:
        return None
    # A number in front of the flow column is taken as the timestamp.
    timestamp = fallback_time
    if column == 1 and len(numbers) >= 2:
        timestamp = numbers[0]
    return {"t": timestamp, "flow": numbers[column] * settings.scale}


# ---------------------------------------------------------------------------
# the device check
# ---------------------------------------------------------------------------


def probe_device(
    settings: CaptureSettings,
    seconds: float = 3.0,
    max_lines: int = 20,
) -> Dict[str, Any]:
    """Read a device for a few seconds and report what it sent.

    A spirometer is a dozen different boxes with a dozen different text
    formats, and the technician has to say where in the line the flow is
    and in which unit the device reports it.  Guessing that at the
    patient is not acceptable, so the app can **check** the device
    first: the port is opened, a few seconds of output are read, and the
    answer says how many lines arrived, how many of them carried a flow
    and what the lines looked like.

    Nothing is analysed here and nothing is stored: the probe reports,
    the session measures.
    """
    seconds = max(0.5, min(float(seconds), 15.0))
    if settings.port == DEMO_PORT:
        return _probe_demo(settings, seconds=seconds, max_lines=max_lines)

    import serial

    try:
        connection = serial.Serial(settings.port, settings.baud, timeout=0.2)
    except Exception as error:
        raise RuntimeError(
            f"the port {settings.port} could not be opened: {error}. "
            "On Linux the account has to be in the dialout group."
        ) from error

    lines: List[str] = []
    parsed: List[Dict[str, float]] = []
    rejected = 0
    index = 0
    deadline = time.time() + seconds
    try:
        buffer = b""
        while time.time() < deadline:
            try:
                chunk = connection.read(4096)
            except Exception as error:  # pragma: no cover - device dependent
                raise RuntimeError(f"the device stopped answering: {error}") from error
            if not chunk:
                continue
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                sample = parse_sample(text, settings, index / settings.sample_rate)
                index += 1
                if sample is None:
                    rejected += 1
                else:
                    parsed.append({"t": sample["t"], "flow": sample["flow"]})
                lines.append(text)
    finally:
        try:
            connection.close()
        except Exception:  # pragma: no cover - defensive
            pass

    return {
        "port": settings.port,
        "baud": settings.baud,
        "demo": False,
        "seconds": seconds,
        "lines": len(lines),
        "parsed": len(parsed),
        "rejected": rejected,
        "raw": lines[:max_lines],
        "samples": parsed[:max_lines],
        "message": _probe_message(len(lines), len(parsed), rejected),
    }


def _probe_demo(
    settings: CaptureSettings,
    seconds: float = 3.0,
    max_lines: int = 20,
) -> Dict[str, Any]:
    """The check of the synthetic signal - it reads no hardware.

    The answer says so, because a technician who checks the device and
    is told "everything is fine" has to know that nothing was read.
    """
    samples = list(_demo_signal(duration=seconds, rate=settings.sample_rate))
    lines = [f"{sample['t']:.3f},{sample['flow']:.4f}" for sample in samples]
    return {
        "port": DEMO_PORT,
        "baud": settings.baud,
        "demo": True,
        "seconds": seconds,
        "lines": len(lines),
        "parsed": len(samples),
        "rejected": 0,
        "raw": lines[:max_lines],
        "samples": [
            {"t": sample["t"], "flow": sample["flow"]} for sample in samples[:max_lines]
        ],
        "message": (
            "this is the synthetic test signal - no hardware was read. "
            "Choose the port of the spirometer to check the real device."
        ),
    }


def _probe_message(lines: int, parsed: int, rejected: int) -> str:
    """What the check found, in words the technician can act on."""
    if lines == 0:
        return (
            "the device sent nothing. Check that the right port and the right "
            "baud rate are set, and that the device is switched on."
        )
    if parsed == 0:
        return (
            f"the device sent {lines} lines but none of them held a flow. "
            "Set the flow column or the sample pattern, and check the unit "
            "factor if the flow is there but far too large or too small."
        )
    if rejected:
        return (
            f"the device sent {lines} lines, {parsed} of them carried a flow "
            f"and {rejected} were skipped (a header or a status line)."
        )
    return f"the device sent {lines} lines and every one of them carried a flow."


#: The three synthetic expirations of the demo signal.  The values
#: differ a little - two real expirations never come out the same - and
#: they differ the way two good efforts do: the two best FVCs and FEV1s
#: are within the 150 ml of the ATS/ERS rule, so the repeatability
#: check has something true to say.
DEMO_EFFORTS = (
    {"pef": 7.4, "tau": 0.85},
    {"pef": 7.2, "tau": 0.88},
    {"pef": 7.6, "tau": 0.83},
)


def _demo_signal(duration: float = 6.0, rate: float = DEFAULT_SAMPLE_RATE) -> Iterator[Dict[str, float]]:
    """Three synthetic forced expirations, the way a spirometer sends them.

    It is a real flow signal - an inspiration, a pause and a forced
    expiration with the shape of a normal loop - so the analysis in the
    front end has something true to work on.  Three of them, because the
    repeatability rule of the ATS/ERS standard needs three maneuvers of
    grade A or B before it can say anything at all.
    """
    step = 1.0 / rate
    rise = 0.11
    t = 0.0
    for effort in DEMO_EFFORTS:
        pef = float(effort["pef"])
        tau = float(effort["tau"])
        # The inspiration.
        inspiration_start = t
        while t - inspiration_start < 1.6:
            shape = math.sin((math.pi * (t - inspiration_start)) / 1.6)
            yield {"t": t, "flow": -5.6 * shape}
            t += step
        # The pause before the effort.
        yield {"t": t, "flow": 0.0}
        t += step
        onset = t
        while t - onset < 6.0:
            elapsed = t - onset
            if elapsed < rise:
                flow = pef * elapsed / rise
            else:
                flow = pef * math.exp(-(elapsed - rise) / tau)
            yield {"t": t, "flow": flow}
            t += step
            if elapsed > 0.3 and flow < 0.05:
                break
        # The rest before the next inspiration.
        yield {"t": t, "flow": 0.0}
        t += step


@dataclass
class SpirometerCapture:
    """One capture session with one device."""

    settings: CaptureSettings = field(default_factory=CaptureSettings)
    _queue: "queue.Queue[Dict[str, Any]]" = field(default_factory=queue.Queue)
    _thread: Optional[threading.Thread] = field(default=None)
    _stop: threading.Event = field(default_factory=threading.Event)
    _serial: Any = field(default=None)
    started_at: Optional[float] = field(default=None)
    samples_seen: int = field(default=0)
    lines_rejected: int = field(default=0)

    # -- the device -------------------------------------------------------

    @staticmethod
    def list_ports() -> List[Dict[str, str]]:
        """The serial ports of the machine, with a description.

        On Linux the user has to be in the ``dialout`` group to open
        one; that is what the empty list usually means.
        """
        ports: List[Dict[str, str]] = [
            {
                "device": DEMO_PORT,
                "description": "synthetic test signal (no hardware)",
                "kind": "demo",
            }
        ]
        try:
            from serial.tools import list_ports as serial_list_ports
        except Exception as error:  # pragma: no cover - pyserial is optional
            logger.warning("the serial ports cannot be listed: %s", error)
            return ports
        for port in serial_list_ports.comports():
            ports.append(
                {
                    "device": port.device,
                    "description": port.description or "serial port",
                    "kind": "serial",
                }
            )
        return ports

    # -- the session ------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, settings: CaptureSettings) -> Dict[str, Any]:
        if self.running:
            raise RuntimeError("a capture is already running")
        self.settings = settings
        self._stop.clear()
        self._queue = queue.Queue()
        self.samples_seen = 0
        self.lines_rejected = 0
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return {
            "port": settings.port,
            "baud": settings.baud,
            "sample_rate": settings.sample_rate,
            "demo": settings.port == DEMO_PORT,
        }

    def stop(self) -> None:
        self._stop.set()
        serial = self._serial
        if serial is not None:
            try:
                serial.close()
            except Exception:  # pragma: no cover - defensive
                pass
            self._serial = None
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        self._queue.put({"event": "stopped"})

    def _run(self) -> None:
        try:
            if self.settings.port == DEMO_PORT:
                self._run_demo()
            else:
                self._run_serial()
        except Exception as error:
            logger.exception("the capture failed")
            self._queue.put({"event": "error", "message": str(error)})
        finally:
            self._queue.put({"event": "stopped"})

    def _run_demo(self) -> None:
        for sample in _demo_signal(rate=self.settings.sample_rate):
            if self._stop.is_set():
                return
            self.samples_seen += 1
            self._queue.put({"event": "sample", **sample, "demo": True})
            time.sleep(1.0 / self.settings.sample_rate)

    def _run_serial(self) -> None:
        import serial

        connection = serial.Serial(
            self.settings.port, self.settings.baud, timeout=0.2
        )
        self._serial = connection
        buffer = b""
        index = 0
        while not self._stop.is_set():
            try:
                chunk = connection.read(4096)
            except Exception as error:  # pragma: no cover - device dependent
                raise RuntimeError(f"the device stopped answering: {error}") from error
            if not chunk:
                continue
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                text = line.decode("utf-8", errors="replace")
                fallback_time = index / self.settings.sample_rate
                sample = parse_sample(text, self.settings, fallback_time)
                index += 1
                if sample is None:
                    self.lines_rejected += 1
                    continue
                self.samples_seen += 1
                self._queue.put({"event": "sample", **sample})

    # -- the stream -------------------------------------------------------

    def stream(self, timeout: float = 0.25) -> Iterator[Dict[str, Any]]:
        """The samples as they arrive.

        The generator ends when the capture is stopped, so the front end
        can simply read until the connection closes.
        """
        while True:
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                if not self.running and self._queue.empty():
                    return
                continue
            yield item
            if item.get("event") == "stopped":
                return
