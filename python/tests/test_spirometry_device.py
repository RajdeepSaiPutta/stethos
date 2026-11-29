"""Tests for the spirometry device capture and for the plugin's input."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from plugins.spirometry.device import (  # noqa: E402
    DEMO_PORT,
    CaptureSettings,
    SpirometerCapture,
    _demo_signal,
    parse_sample,
)
from plugins.spirometry import extract_parameters  # noqa: E402


# ---------------------------------------------------------------------------
# the sample parser
# ---------------------------------------------------------------------------


def test_a_line_with_one_number_is_the_flow():
    sample = parse_sample("-4.83", CaptureSettings(), 1.5)
    assert sample == {"t": 1.5, "flow": -4.83}


def test_the_column_selects_the_flow():
    settings = CaptureSettings(column=1)
    sample = parse_sample("12.5, 7.25", settings, 0.0)
    assert sample is not None
    assert sample["flow"] == 7.25
    assert sample["t"] == pytest.approx(12.5)


def test_a_timestamp_and_a_flow():
    settings = CaptureSettings()
    sample = parse_sample("0.012,-4.83", settings, 0.0)
    assert sample is not None
    assert sample["flow"] == -4.83
    assert sample["t"] == pytest.approx(0.012)


def test_the_scale_converts_the_unit_of_the_device():
    settings = CaptureSettings(scale=0.001)
    sample = parse_sample("4830", settings, 0.0)
    assert sample is not None
    assert sample["flow"] == pytest.approx(4.83)


def test_a_pattern_picks_the_flow_and_the_time():
    settings = CaptureSettings(pattern=r"t=(?P<time>[-\d.]+) f=(?P<flow>[-\d.]+)")
    sample = parse_sample("t=1.25 f=-3.5", settings, 0.0)
    assert sample == {"t": 1.25, "flow": -3.5}


def test_a_line_without_a_flow_is_skipped():
    assert parse_sample("READY", CaptureSettings(), 0.0) is None
    assert parse_sample("", CaptureSettings(), 0.0) is None
    assert parse_sample("12", CaptureSettings(column=3), 0.0) is None


def test_a_broken_pattern_is_reported():
    with pytest.raises(ValueError):
        CaptureSettings(pattern="(unclosed").compiled_pattern()


# ---------------------------------------------------------------------------
# the capture
# ---------------------------------------------------------------------------


def test_the_demo_port_is_always_offered():
    ports = SpirometerCapture.list_ports()
    assert any(port["device"] == DEMO_PORT for port in ports)


def test_the_demo_capture_sends_samples():
    capture = SpirometerCapture(settings=CaptureSettings(port=DEMO_PORT, sample_rate=50))
    capture.start(capture.settings)
    samples = []
    stream = capture.stream(timeout=0.5)
    try:
        # The synthetic signal starts with an inspiration, so the
        # expiration arrives only after a moment.
        for _ in range(400):
            item = next(stream)
            if item.get("event") == "sample":
                samples.append(item)
            if any(sample["flow"] > 3.0 for sample in samples):
                break
    except StopIteration:
        pass
    finally:
        capture.stop()
    assert len(samples) >= 10
    assert all("t" in sample and "flow" in sample for sample in samples)
    # The signal has to have an inspiration and an expiration in it.
    flows = [sample["flow"] for sample in samples]
    assert min(flows) < -1.0
    assert max(flows) > 3.0


def test_the_demo_signal_holds_three_expirations():
    """The repeatability rule needs three maneuvers of grade A or B.

    A test signal with one effort could never show it, and the test
    signal is what a technician uses to try the whole workflow out
    without any hardware.
    """
    samples = list(_demo_signal(rate=50))
    assert len(samples) > 800

    # The expirations are the runs of positive flow.  There are three of
    # them, and each of them is followed by a quiet stretch.
    runs = 0
    active = False
    for sample in samples:
        if sample["flow"] > 0.5 and not active:
            runs += 1
            active = True
        elif sample["flow"] <= 0.5:
            active = False
    assert runs == 3


def test_the_demo_signal_is_the_same_as_the_one_in_the_front_end():
    """The browser and the sidecar have to play the same signal.

    The front end has its own copy of the synthetic signal (the device
    port of the sidecar is only one of the three sources).  If the two
    drifted apart, the technician would see different numbers in the
    test and in the real run.
    """
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    python_script = (
        "import json, sys;"
        "sys.path.insert(0, 'python');"
        "from plugins.spirometry.device import _demo_signal;"
        "print(json.dumps([{'t': s['t'], 'flow': s['flow']} "
        "for s in _demo_signal(rate=100)]))"
    )
    out = subprocess.run(
        ["python3", "-c", python_script],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    sidecar = json.loads(out.stdout)

    # The TypeScript signal is read through node, which can strip the
    # types itself.
    node_script = (
        "import { demoSignal } from './src/lib/device/flowSource.ts';"
        "console.log(JSON.stringify(demoSignal(100)));"
    )
    out = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", node_script],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    front_end = json.loads(out.stdout)

    assert len(front_end) == len(sidecar)
    for index, (a, b) in enumerate(zip(front_end, sidecar)):
        assert abs(a["t"] - b["t"]) < 1e-9, f"the time differs at {index}"
        assert abs(a["flow"] - b["flow"]) < 1e-9, f"the flow differs at {index}"


# ---------------------------------------------------------------------------
# the plugin's input
# ---------------------------------------------------------------------------


def test_the_parameters_are_found_in_the_nested_object():
    values = extract_parameters(
        {"parameters": {"FVC": 2.9, "FEV1": 1.7, "FEV1_FVC": 0.586, "PEF": 8.5}}
    )
    assert values["FVC"] == pytest.approx(2.9)
    assert values["FEV1"] == pytest.approx(1.7)
    assert values["PEF"] == pytest.approx(8.5)


def test_the_parameters_are_found_in_the_flat_object():
    values = extract_parameters({"FVC": 3.2, "FEV1": 2.4})
    assert values["FVC"] == pytest.approx(3.2)
    assert values["FEV1"] == pytest.approx(2.4)


def test_the_units_of_the_device_are_converted():
    values = extract_parameters({"fvc_l": 2.9, "fev1_l": 1.7, "pef_lmin": 320.0})
    assert values["FVC"] == pytest.approx(2.9)
    assert values["PEF"] == pytest.approx(320.0 / 60.0)


def test_the_ratio_is_computed_when_it_is_missing():
    values = extract_parameters({"FVC": 2.0, "FEV1": 1.4})
    assert values["FEV1_FVC"] == pytest.approx(0.7)


def test_the_flow_volume_loop_fills_in_the_missing_values():
    values = extract_parameters(
        {"flow_volume": {"volume_exp": [0.0, 1.0, 2.5], "flow_exp": [0.0, 6.0, 3.0]}}
    )
    assert values["FVC"] == pytest.approx(2.5)
    assert values["PEF"] == pytest.approx(6.0)


def test_a_record_without_parameters_yields_nothing():
    assert extract_parameters({"note": "no numbers here"}) == {}


def test_the_plugin_refuses_a_file_without_parameters(tmp_path):
    from plugins.base import InferenceInput
    from plugins.base.model_manager import ModelManager
    from plugins.base import registry
    from plugins.spirometry import register_spirometry_plugin

    register_spirometry_plugin(
        model_key="spirometry_v1", model_manager=ModelManager(PYTHON_ROOT / "models")
    )
    plugin = registry.get("spirometry")
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"note": "nothing here"}), encoding="utf-8")
    output = plugin.run_inference(
        InferenceInput(modality="spirometry", data_path=str(path))
    )
    assert output.success is False
    assert "no pulmonary function parameters" in (output.error or "")


def test_only_the_measured_parameters_are_reported():
    """A parameter that was not measured is missing, not zero.

    The report of a live session carries FVC, FEV1, the ratio, the peak
    flow, the FEF and the inspired volume - and nothing else.  The
    other parameters of the model (the MVV, the TLC, the RV, the DLCO)
    are not measured by a spirometer, and a panel that shows "DLCO
    0.00" says that the patient has no gas transfer.
    """
    from plugins.base import InferenceInput
    from plugins.base.model_manager import ModelManager
    from plugins.base import registry
    from plugins.spirometry import register_spirometry_plugin

    register_spirometry_plugin(
        model_key="spirometry_v1", model_manager=ModelManager(PYTHON_ROOT / "models")
    )
    plugin = registry.get("spirometry")
    output = plugin.run_inference(
        InferenceInput(
            modality="spirometry",
            data_path="",
            data={
                "parameters": {
                    "FVC": 6.64,
                    "FEV1": 4.45,
                    "FEV1_FVC": 0.67,
                    "PEF": 7.2,
                }
            },
        )
    )
    assert output.success is True
    measured = output.results["measured_values"]
    assert measured["FVC"] == pytest.approx(6.64)
    assert measured["FEV1"] == pytest.approx(4.45)
    assert measured["PEF"] == pytest.approx(7.2)
    # The parameters that were not measured are not in the report.
    for missing in ("DLCO", "TLC", "RV", "MVV", "FIF50"):
        assert missing not in measured, f"{missing} was not measured"
    # The model's own numbers are still there - under their own name.
    assert "predicted_values" in output.results
    assert output.results["clinical_note"]
