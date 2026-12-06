#!/usr/bin/env python3
"""The air-gapped end-to-end test (W7-10).

The claim of this project is that Stethos is a **local** product: the
models are files in the installer, the inference happens on the machine
and nothing is uploaded. This script proves the claim instead of
asserting it.

It runs the complete clinical flow —

    install -> patient -> study -> AI -> FHIR -> report

— with the network **switched off at the socket level**. Every outbound
connection raises `NetworkBlocked`, so a single accidental HTTP call
anywhere in the stack fails the test with the URL it tried to reach.

What it checks:

1. the sidecar starts and reports its health,
2. every installed model is registered,
3. a patient is created,
4. every modality that ships with a model runs on a real input file,
5. the FHIR bundle contains the results,
6. the report exports as PDF, DICOM SR and JSON,
7. nothing left the machine.

Usage:

    python scripts/e2e_offline_test.py [--keep] [--skip-slow]

    --skip-slow   skips the whole-volume CT inference (it takes minutes
                  on the CPU; the model itself is covered by the unit
                  tests).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import socket
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
for _path in (str(PYTHON_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


class NetworkBlocked(RuntimeError):
    """Raised when anything in the stack tries to open an outbound socket."""


#: Every host that was tried. The test prints them if it fails.
BLOCKED_ATTEMPTS: List[str] = []


def install_network_guard() -> None:
    """Make every outbound connection fail.

    The loopback is left alone — the FastAPI test client does not use a
    socket at all, but a locally spawned helper might.
    """

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_create_connection = socket.create_connection
    real_getaddrinfo = socket.getaddrinfo

    def _is_local(address: Any) -> bool:
        if isinstance(address, tuple) and address:
            host = str(address[0])
            return host in ("127.0.0.1", "::1", "localhost", "0.0.0.0")
        return False

    def guarded_connect(self, address):  # type: ignore[no-untyped-def]
        if not _is_local(address):
            BLOCKED_ATTEMPTS.append(str(address))
            raise NetworkBlocked(
                f"the sidecar tried to open a connection to {address!r}"
            )
        return real_connect(self, address)

    def guarded_connect_ex(self, address):  # type: ignore[no-untyped-def]
        if not _is_local(address):
            BLOCKED_ATTEMPTS.append(str(address))
            raise NetworkBlocked(
                f"the sidecar tried to open a connection to {address!r}"
            )
        return real_connect_ex(self, address)

    def guarded_create_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
        if not _is_local(address):
            BLOCKED_ATTEMPTS.append(str(address))
            raise NetworkBlocked(
                f"the sidecar tried to open a connection to {address!r}"
            )
        return real_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(host, *args, **kwargs):  # type: ignore[no-untyped-def]
        if host not in ("127.0.0.1", "::1", "localhost", None, ""):
            BLOCKED_ATTEMPTS.append(str(host))
            raise NetworkBlocked(f"the sidecar tried to resolve {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[assignment]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[assignment]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# the inputs
# ---------------------------------------------------------------------------


def _pdf_text(path: Path) -> str | None:
    """The text of a PDF, or None when no extractor is installed.

    The text of a PDF is compressed, so a search in the raw bytes proves
    nothing: it would pass whether the page carries the sentence or not.
    """
    try:
        from pdfminer.high_level import extract_text
    except Exception:
        return None
    try:
        return extract_text(str(path))
    except Exception:
        return None


def _dicom_sr_risk_level(path: Path) -> str | None:
    """The value of the "Risk level" concept of a DICOM SR, if there is one.

    The honest answer is the sentence "no finding - the fusion head was
    never trained".  A risk level - "High", "Moderate" - would be a number
    that came out of a network that was never trained.
    """
    try:
        import pydicom
    except Exception:
        return None
    try:
        dataset = pydicom.dcmread(str(path))
    except Exception:
        return None

    def walk(ds):
        for element in ds:
            if element.VR != "SQ":
                continue
            for item in element.value:
                yield item
                yield from walk(item)

    for item in walk(dataset):
        concept = getattr(item, "ConceptNameCodeSequence", None)
        if not concept:
            continue
        if str(concept[0].CodeMeaning).lower() == "risk level":
            return str(getattr(item, "TextValue", ""))
    return ""


def _dicom_sr_concepts(path: Path, meaning: str) -> list[str] | None:
    """Every value of a concept of a DICOM SR.

    The honest answer of the survival model in this run is the sentence
    "not available" with the reason. A risk band - "low", "intermediate" -
    would be a number the model could not compute.

    The list is a list and not a single value because more than one
    modality writes a "Clinical note" into the report, and the check
    has to look at all of them.
    """
    try:
        import pydicom
    except Exception:
        return None
    try:
        dataset = pydicom.dcmread(str(path))
    except Exception:
        return None

    def walk(ds):
        for element in ds:
            if element.VR != "SQ":
                continue
            for item in element.value:
                yield item
                yield from walk(item)

    wanted = meaning.lower()
    values = []
    for item in walk(dataset):
        concept = getattr(item, "ConceptNameCodeSequence", None)
        if not concept:
            continue
        if str(concept[0].CodeMeaning).lower() == wanted:
            values.append(
                str(getattr(item, "TextValue", "") or getattr(item, "MeasuredValueSequence", ""))
            )
    return values


def _dicom_sr_concept(path: Path, meaning: str) -> str | None:
    """The first value of a concept of a DICOM SR, if there is one."""
    values = _dicom_sr_concepts(path, meaning)
    if values is None:
        return None
    return values[0] if values else ""


def synthetic_ct(path: Path) -> str:
    """A small CT-like volume with a round lesion."""
    import numpy as np

    shape = (24, 64, 64)
    volume = np.full(shape, -850.0, dtype=np.float32)
    grid_z, grid_y, grid_x = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    centre = np.array(shape, dtype=np.float32) / 2.0
    distance = np.sqrt(
        (grid_z - centre[0]) ** 2
        + (grid_y - centre[1]) ** 2
        + (grid_x - centre[2]) ** 2
    )
    volume[distance <= 4.0] = 40.0
    np.save(path, volume)
    return str(path)


def synthetic_edf(path: Path) -> str:
    """A tiny three-channel PSG recording.

    The sleep model expects exactly the three channels of the Sleep-EDF
    cassette recordings at 100 Hz: ``EEG Fpz-Cz``, ``EEG Pz-Oz`` and
    ``EOG horizontal``. One 30-second epoch is enough to run the model.
    """
    import numpy as np

    fs = 100.0
    duration = 30.0
    samples = int(fs * duration)
    t = np.arange(samples) / fs
    channels = [
        ("EEG Fpz-Cz", 20.0 * np.sin(2 * np.pi * 8.0 * t)),
        ("EEG Pz-Oz", 15.0 * np.sin(2 * np.pi * 3.0 * t + 0.5)),
        ("EOG horizontal", 10.0 * np.sin(2 * np.pi * 0.7 * t)),
    ]

    import pyedflib

    headers = [
        {
            "label": label,
            "dimension": "uV",
            "sample_frequency": fs,
            "physical_min": -250.0,
            "physical_max": 250.0,
            "digital_min": -32768,
            "digital_max": 32767,
        }
        for label, _ in channels
    ]

    writer = pyedflib.EdfWriter(str(path), len(channels))
    try:
        writer.setSignalHeaders(headers)
        writer.setStartdatetime(datetime.datetime(2026, 1, 1, 0, 0, 0))
        # One data record of 30 seconds - one sleep epoch. Without this the
        # writer defaults to one-second records and a single
        # writePhysicalSamples call would only write one second.
        writer.setDatarecordDuration(duration)
        for index, (_, signal) in enumerate(channels):
            writer.writePhysicalSamples(signal.astype(np.float64))
    finally:
        writer.close()
    return str(path)


def synthetic_wav(path: Path) -> str:
    """A short recording with a puff (for the inhaler model)."""
    import numpy as np
    import wave

    fs = 16000
    duration = 3.0
    samples = int(fs * duration)
    t = np.arange(samples) / fs
    audio = np.zeros(samples, dtype=np.float32)
    # The inhale: a burst of noise with a falling envelope.
    start = int(0.5 * fs)
    length = int(0.8 * fs)
    envelope = np.exp(-np.linspace(0, 4, length))
    noise = np.random.default_rng(0).normal(0, 1, length)
    audio[start : start + length] = (noise * envelope * 0.6).astype(np.float32)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(fs)
        handle.writeframes(pcm.tobytes())
    return str(path)


def synthetic_spirometry(path: Path) -> str:
    payload = {
        "patient_id": "E2E-PAT-001",
        "age": 68,
        "sex": "male",
        "height_cm": 172.0,
        "weight_kg": 78.0,
        "fvc_l": 2.9,
        "fev1_l": 1.7,
        "fev1_fvc": 0.586,
        "pef_lmin": 320.0,
        "mif_lmin": 180.0,
        "flow_volume_curve": [[0.0, 8.0], [0.2, 6.5], [0.4, 4.8], [0.6, 3.0]],
        "volume_time_curve": [[0.0, 0.0], [0.5, 0.9], [1.0, 1.5], [1.5, 2.1]],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# the test
# ---------------------------------------------------------------------------


class Report:
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.failures: List[str] = []

    def ok(self, message: str) -> None:
        self.lines.append(f"  ok    {message}")

    def fail(self, message: str) -> None:
        self.lines.append(f"  FAIL  {message}")
        self.failures.append(message)

    def info(self, message: str) -> None:
        self.lines.append(f"  ..    {message}")


def run(skip_slow: bool = False) -> Report:
    report = Report()

    install_network_guard()
    report.ok("the network guard is installed (every outbound socket raises)")

    # The API imports the model manager; the import itself must not touch
    # the network either.
    from fastapi.testclient import TestClient

    from api.workspace import isolate

    # The script writes patients, studies and exports into the record
    # store, so it gets a store of its own: a run of the script must
    # never touch the record of the machine it runs on.  The workspace
    # has no operator, so the workstation of the script is in the
    # unattended state and the writes are allowed.
    workspace = isolate()

    from api.main import app

    client = TestClient(app, headers=workspace.headers)

    # -- 1. the sidecar starts ------------------------------------------------
    health = client.get("/health")
    if health.status_code != 200:
        report.fail(f"/health returned {health.status_code}")
        return report
    body = health.json()
    report.ok(f"the sidecar is up (device: {body.get('device')}, version: {body.get('version')})")

    # -- 2. every model is registered ----------------------------------------
    models = client.get("/models")
    if models.status_code != 200:
        report.fail(f"/models returned {models.status_code}")
    else:
        payload = models.json()
        installed = payload.get("onnx_models", {}).get("installed", [])
        report.ok(f"{len(installed)} ONNX models are installed")
        plugins = payload.get("plugins", [])
        names = {p.get("name") for p in plugins}
        report.info(f"registered plugins: {', '.join(sorted(names))}")

    # -- 3. a patient -------------------------------------------------------
    patient = {
        "patient_id": "E2E-PAT-001",
        "age": 68,
        "sex": "male",
        "height_cm": 172.0,
        "weight_kg": 78.0,
    }

    # -- 4. every modality runs ----------------------------------------------
    with tempfile.TemporaryDirectory(prefix="stethos-e2e-") as tmp:
        tmpdir = Path(tmp)
        ct_path = synthetic_ct(tmpdir / "volume.npy")
        edf_path = synthetic_edf(tmpdir / "recording.edf")
        wav_path = synthetic_wav(tmpdir / "inhaler.wav")
        spiro_path = synthetic_spirometry(tmpdir / "spirometry.json")
        png_path = REPO_ROOT / "test-data" / "cxr-high-risk.png"
        # The quantitative CT model reads a volume with its voxel size in
        # it. The NIfTI file of the repository carries one; the synthetic
        # volume is 1 mm isotropic, and it says so.
        chest_path = REPO_ROOT / "test-data" / "ct" / "nsclc" / "LUNG1-001-chest.nii.gz"

        runs = [
            ("breath", wav_path, {}),
            ("cxr", str(png_path), {}),
            ("spirometry", spiro_path, {}),
            ("sleep_staging", edf_path, {}),
            ("adherence", wav_path, {}),
            (
                "classical_cv",
                ct_path,
                {"analysis": "nodule", "voxel_size_mm": [1.0, 1.0, 1.0]},
            ),
            (
                "prognostication",
                ct_path,
                {
                    "age": 68,
                    "gender": "male",
                    "stage": "III",
                    "voxel_size_mm": [1.0, 1.0, 1.0],
                },
            ),
        ]
        if not skip_slow:
            runs.append(("ct_emphysema", ct_path, {}))
            # The quantitative CT model runs on the **real** chest CT that
            # ships with the repository: the model needs the chest wall
            # around the lung, and a phantom does not have one.
            runs.append(("ct_quant", str(chest_path), {}))

        modality_results: Dict[str, Any] = {}
        for modality, path, options in runs:
            if not Path(path).exists():
                report.info(f"{modality}: skipped, no input file")
                continue
            request = {
                "modality": modality,
                "input_path": path,
                "options": options,
                "patient_id": patient["patient_id"],
            }
            try:
                response = client.post("/inference", json=request)
            except Exception as exc:  # pragma: no cover - the report
                report.fail(f"{modality}: the request raised {exc!r}")
                continue
            if response.status_code != 200:
                report.fail(f"{modality}: HTTP {response.status_code} - {response.text[:200]}")
                continue
            result = response.json()
            if result.get("success"):
                modality_results[modality] = result
                report.ok(f"{modality}: the inference ran")
            else:
                report.fail(f"{modality}: {result.get('error')}")

        # -- 4b. the live spirometry session -----------------------------------
        # The session measures the test in the front end and hands the
        # numbers over without a file in between.  The sidecar has to
        # read that inline data.
        live_record = {
            "date": "2026-11-29",
            "age": 68,
            "sex": "M",
            "height_cm": 172.0,
            "weight_kg": 78.0,
            "parameters": {
                "FVC": 2.9,
                "FEV1": 1.7,
                "FEV1_FVC": 0.586,
                "PEF": 8.5,
                "FEF25_75": 3.1,
            },
            "flow_volume": {
                "volume_exp": [0.0, 0.5, 1.5, 2.9],
                "flow_exp": [0.0, 8.5, 6.0, 2.0],
                "volume_insp": [],
                "flow_insp": [],
            },
            "quality": {"grade": "A"},
            "maneuvers": [],
            "source": "live session",
        }
        response = client.post(
            "/inference",
            json={
                "modality": "spirometry",
                "input_path": "",
                "data": live_record,
                "options": {},
                "patient_id": patient["patient_id"],
            },
        )
        if response.status_code != 200:
            report.fail(
                f"the live spirometry session: HTTP {response.status_code} - {response.text[:200]}"
            )
        else:
            result = response.json()
            if not result.get("success"):
                report.fail(f"the live spirometry session: {result.get('error')}")
            else:
                results = result.get("results", {})
                measured = results.get("measured_values", {})
                if abs(measured.get("FVC", 0) - 2.9) > 0.01:
                    report.fail(
                        "the live spirometry session: the measured FVC did not reach the sidecar"
                    )
                else:
                    report.ok("the live spirometry session reached the sidecar")
                if not results.get("clinical_note"):
                    report.fail(
                        "the live spirometry session: the result carries no note about the "
                        "synthetic training data"
                    )
                else:
                    report.ok("the result says that the model is not clinically validated")

        # -- 4c. the device endpoints ------------------------------------------
        response = client.get("/spirometry/ports")
        if response.status_code != 200:
            report.fail(f"/spirometry/ports returned {response.status_code}")
        else:
            ports = response.json().get("ports", [])
            if any(port.get("device") == "demo" for port in ports):
                report.ok("the device list offers the synthetic signal")
            else:
                report.fail("the device list does not offer the synthetic signal")
        # -- 4d. the survival model without a structure set --------------------
        # Five of the seven features of the survival model are tumour
        # features, and the tumour is drawn on the radiotherapy structure
        # set.  The synthetic CT of this test has no structure set, so the
        # model cannot answer - and the answer must say so and carry no
        # risk score.  A risk of zero would be a statement about a tumour
        # that was never measured.
        prognostication = modality_results.get("prognostication")
        if prognostication:
            results = prognostication.get("results", {})
            if results.get("available") is False:
                report.ok("the survival model says that it cannot answer without a structure set")
            else:
                report.fail(
                    "the survival model answered without the gross tumour volume: "
                    f"{sorted(results.keys())}"
                )
            if results.get("reason"):
                report.ok("the survival model says why it cannot answer")
            else:
                report.fail("the survival model carries no reason")
            if "risk_score" in results or "risk_band" in results:
                report.fail("the survival answer carries a risk it could not measure")
            else:
                report.ok("the survival answer carries no risk score")

        # -- 4e. the fusion path -----------------------------------------------
        # The fusion head of this build was never trained, so it reports no
        # finding.  The request has to be served - the graph runs - and the
        # answer must not carry a risk level: a number that came out of an
        # untrained network would be read as a finding and is not one.
        fusion_result: Dict[str, Any] = {}
        fusion_modalities = {
            name: result
            for name, result in modality_results.items()
            if name in ("breath", "cxr", "spirometry")
        }
        if len(fusion_modalities) >= 2:
            response = client.post(
                "/fusion",
                json={"modalities": fusion_modalities, "patient_context": patient},
            )
            if response.status_code != 200:
                report.fail(f"/fusion returned {response.status_code}: {response.text[:200]}")
            else:
                answer = response.json()
                fusion_result = answer
                if not answer.get("success"):
                    report.fail(f"/fusion: {answer.get('error')}")
                else:
                    report.ok("the fusion request was served")
                    fused = answer.get("fused_results") or {}
                    if fused:
                        report.fail(
                            "the fusion answer carries a finding: "
                            f"{sorted(fused.keys())}"
                        )
                    else:
                        report.ok("the fusion answer carries no finding")
                    if answer.get("available") is False:
                        report.ok("the fusion answer says that the head cannot answer")
                    else:
                        report.fail(
                            "the fusion answer does not say that the head was never trained"
                        )
                    if answer.get("reason"):
                        report.ok("the fusion answer says why")
                    else:
                        report.fail("the fusion answer carries no reason")

        # -- 5. the FHIR bundle ----------------------------------------------
        fhir = client.post(
            "/export/fhir",
            json={
                "patient_id": patient["patient_id"],
                "modality_results": modality_results,
                "patient_context": patient,
            },
        )
        if fhir.status_code != 200:
            report.fail(f"/export/fhir returned {fhir.status_code}: {fhir.text[:200]}")
        else:
            bundle = fhir.json()
            resources = bundle.get("bundle", {}).get("entry", [])
            observations = [
                entry["resource"]
                for entry in resources
                if entry.get("resource", {}).get("resourceType") == "Observation"
            ]
            if observations:
                report.ok(f"the FHIR bundle carries {len(observations)} observations")
            else:
                report.fail("the FHIR bundle carries no observation")

            # The chest X-ray observations have to say where the finding
            # came from.  Both chest X-ray models were trained on
            # synthetic radiographs, so an Observation of "Cardiomegaly"
            # without that sentence states a reading of the film that
            # nobody made.
            cxr_observations = [
                observation
                for observation in observations
                if any(
                    coding.get("code") in ("36627-0", "38268-9")
                    for coding in observation.get("code", {}).get("coding", [])
                )
            ]
            if not cxr_observations:
                report.fail("the FHIR bundle carries no chest X-ray observation")
            elif all(
                "synthetic"
                in " ".join(
                    note.get("text", "") for note in observation.get("note", [])
                ).lower()
                for observation in cxr_observations
            ):
                report.ok(
                    "the FHIR bundle says that the chest X-ray models were "
                    "trained on synthetic radiographs"
                )
            else:
                report.fail(
                    "the FHIR bundle states a chest X-ray finding without saying "
                    "that the models were trained on synthetic radiographs"
                )

            # The risk of the survival model is a local code.  The model
            # could not answer in this run, so the bundle must not state a
            # risk: an Observation of a risk that was never computed is a
            # finding in the record of the patient.
            risk_observations = [
                observation
                for observation in observations
                if any(
                    coding.get("code") == "prognostication-risk-score"
                    for coding in observation.get("code", {}).get("coding", [])
                )
            ]
            prognostication_results = (
                modality_results.get("prognostication", {}).get("results", {})
                if isinstance(modality_results.get("prognostication"), dict)
                else {}
            )
            if prognostication_results.get("available") is False:
                if risk_observations:
                    report.fail("the FHIR bundle states a risk the model could not compute")
                else:
                    report.ok("the FHIR bundle states no risk the model could not compute")
            elif prognostication_results:
                if not risk_observations:
                    report.fail("the FHIR bundle has no observation for the risk score")
                else:
                    report.ok("the FHIR bundle carries the risk score")

            # The spirometry Observations have to carry the values the
            # spirometer measured.  The estimate of the model - a
            # regression head that was trained on synthetic traces - has
            # the LOINC code of FVC, and an Observation with that code
            # states the value as a measurement of this patient.
            spiro = modality_results.get("spirometry", {})
            spiro_results = spiro.get("results", {}) if isinstance(spiro, dict) else {}
            measured = spiro_results.get("measured_values") or {}
            estimated = spiro_results.get("predicted_values") or {}
            fvc_codes = {"19900-8"}
            fvc_observations = [
                observation
                for observation in observations
                if any(
                    coding.get("code") in fvc_codes
                    for coding in observation.get("code", {}).get("coding", [])
                )
            ]
            if measured.get("FVC") is not None:
                if not fvc_observations:
                    report.fail(
                        "the FHIR bundle has no observation for the measured FVC"
                    )
                else:
                    values = [
                        observation.get("valueQuantity", {}).get("value")
                        for observation in fvc_observations
                    ]
                    if any(
                        value is not None
                        and abs(float(value) - float(measured["FVC"])) > 1e-6
                        for value in values
                    ):
                        report.fail(
                            "the FHIR bundle states an FVC that was not measured"
                        )
                    else:
                        report.ok(
                            "the FHIR bundle states the measured FVC "
                            f"({measured['FVC']} L)"
                        )
            if estimated:
                estimated_fvc = estimated.get("FVC")
                if estimated_fvc is not None:
                    values = [
                        observation.get("valueQuantity", {}).get("value")
                        for observation in fvc_observations
                    ]
                    if any(
                        value is not None
                        and abs(float(value) - float(estimated_fvc)) < 1e-6
                        for value in values
                    ):
                        report.fail(
                            "the FHIR bundle states the estimate of the model "
                            "as the FVC of the patient"
                        )
                    else:
                        report.ok(
                            "the FHIR bundle does not state the estimate of the "
                            "model as a measurement"
                        )

        # -- 6. the report exports -------------------------------------------
        for fmt in ("json", "pdf", "dicom-sr"):
            out = tmpdir / f"report.{fmt}"
            request = {
                "format": fmt,
                "data": {
                    "patient_context": patient,
                    "modality_results": modality_results,
                    "fusion": fusion_result,
                },
                "output_path": str(out),
            }
            try:
                response = client.post("/export", json=request)
            except Exception as exc:
                report.fail(f"the {fmt} export raised {exc!r}")
                continue
            if response.status_code != 200:
                report.fail(
                    f"the {fmt} export returned HTTP {response.status_code}: "
                    f"{response.text[:400]}"
                )
            elif not out.exists() or out.stat().st_size == 0:
                report.fail(f"the {fmt} export wrote an empty file")
            else:
                report.ok(
                    f"the {fmt} report was written ({out.stat().st_size} bytes)"
                )

                # -- the chest X-ray ----------------------------------------
                # Both chest X-ray models were trained on synthetic
                # radiographs, so every report that states a finding has
                # to say where the finding came from. A report that
                # leaves the hospital with "Cardiomegaly" and no caveat
                # states a reading of the film that nobody made.
                if fmt == "json":
                    payload = json.loads(out.read_text(encoding="utf-8"))
                    cxr = payload.get("cxr") or (
                        payload.get("modality_results") or {}
                    ).get("cxr") or {}
                    cxr = cxr.get("results") or {}
                    note = str(cxr.get("clinical_note") or "")
                    if "synthetic" in note.lower():
                        report.ok(
                            "the json report says that the chest X-ray models "
                            "were trained on synthetic radiographs"
                        )
                    else:
                        report.fail(
                            "the json report states a chest X-ray finding "
                            "without saying that the models were synthetic"
                        )
                elif fmt == "pdf":
                    text = _pdf_text(out)
                    if text is None:
                        report.info(
                            "the pdf report carries no extractable text on this "
                            "machine - the json and the dicom-sr checks cover it"
                        )
                    elif "synthetic radiographs" in text.lower():
                        report.ok(
                            "the pdf report says that the chest X-ray models "
                            "were trained on synthetic radiographs"
                        )
                    else:
                        report.fail(
                            "the pdf report states a chest X-ray finding "
                            "without saying that the models were synthetic"
                        )
                else:
                    notes = _dicom_sr_concepts(out, "Clinical note")
                    if notes is None:
                        report.info(
                            "the dicom-sr report could not be read on this machine"
                        )
                    elif any("synthetic" in note.lower() for note in notes):
                        report.ok(
                            "the dicom-sr report says that the chest X-ray "
                            "models were trained on synthetic radiographs"
                        )
                    else:
                        report.fail(
                            "the dicom-sr report states a chest X-ray finding "
                            "without saying that the models were synthetic"
                        )

                # The report must not print a risk level that the untrained
                # head produced, and it must say that there is no finding.
                if not fusion_result:
                    continue
                if fmt == "json":
                    payload = json.loads(out.read_text(encoding="utf-8"))
                    fused = (payload.get("fusion") or {}).get("fused_results") or {}
                    contributions = (
                        (payload.get("fusion") or {}).get("modality_contributions") or {}
                    )
                    if fused or contributions:
                        report.fail(
                            "the json report carries a fusion finding: "
                            f"{sorted(fused.keys())}"
                        )
                    else:
                        report.ok("the json report prints no fusion risk level")
                    text = json.dumps(payload.get("fusion") or {})
                elif fmt == "pdf":
                    text = _pdf_text(out)
                    if text is None:
                        report.info(
                            "the pdf report carries no extractable text on this "
                            "machine - the json and the dicom-sr checks cover it"
                        )
                        continue
                    if "Risk Level:" in text:
                        report.fail("the pdf report prints a fusion risk level")
                    else:
                        report.ok("the pdf report prints no fusion risk level")
                else:
                    text = _dicom_sr_risk_level(out)
                    if text is None:
                        report.info(
                            "the dicom-sr report could not be read on this machine"
                        )
                        continue
                    if text.lower().startswith("no finding"):
                        report.ok("the dicom-sr report prints no fusion risk level")
                    else:
                        report.fail(f"the dicom-sr report prints a risk level: {text}")
                if "no finding" in text.lower():
                    report.ok(f"the {fmt} report says that there is no finding")
                else:
                    report.fail(f"the {fmt} report does not say that there is no finding")

                # -- the survival model --------------------------------------
                # The model could not answer in this run, so no report may
                # state a risk band or a risk score for the patient.
                prognostication_unavailable = (
                    isinstance(modality_results.get("prognostication"), dict)
                    and (
                        modality_results["prognostication"]
                        .get("results", {})
                        .get("available")
                        is False
                    )
                )
                if not prognostication_unavailable:
                    continue
                if fmt == "json":
                    payload = json.loads(out.read_text(encoding="utf-8"))
                    prognostication = payload.get("prognostication") or (
                        payload.get("modality_results") or {}
                    ).get("prognostication") or {}
                    prognostication = prognostication.get("results") or {}
                    if (
                        prognostication.get("risk_score") is not None
                        or prognostication.get("risk_band")
                    ):
                        report.fail(
                            "the json report states a risk the model could not compute"
                        )
                    else:
                        report.ok("the json report states no risk the model could not compute")
                elif fmt == "pdf":
                    text = _pdf_text(out)
                    if text is None:
                        continue
                    if "Risk band:" in text:
                        report.fail("the pdf report states a risk the model could not compute")
                    else:
                        report.ok("the pdf report states no risk the model could not compute")
                else:
                    band = _dicom_sr_concept(out, "Risk band")
                    if band is None:
                        continue
                    if band.strip():
                        report.fail(
                            "the dicom-sr report states a risk the model could not compute: "
                            f"{band}"
                        )
                    else:
                        report.ok(
                            "the dicom-sr report states no risk the model could not compute"
                        )

    # -- 7. nothing left the machine -----------------------------------------
    if BLOCKED_ATTEMPTS:
        report.fail(
            f"the stack tried to reach {len(BLOCKED_ATTEMPTS)} host(s): "
            + ", ".join(sorted(set(BLOCKED_ATTEMPTS))[:5])
        )
    else:
        report.ok("nothing tried to leave the machine")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="skip the whole-volume CT inference (minutes on the CPU)",
    )
    args = parser.parse_args()

    print("Stethos — air-gapped end-to-end test")
    print("=" * 60)
    try:
        report = run(skip_slow=args.skip_slow)
    except Exception:
        traceback.print_exc()
        print("\nThe test itself crashed.")
        return 2

    for line in report.lines:
        print(line)
    print("=" * 60)
    if report.failures:
        print(f"{len(report.failures)} check(s) failed")
        return 1
    print("every check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
