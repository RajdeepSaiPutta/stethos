"""stethos sidecar
Local-only inference API for the stethos desktop shell.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
import asyncio
import os
import sys
import uvicorn
import logging
from pathlib import Path
import tempfile
import shutil
import json
import base64
import hashlib
import uuid
from datetime import datetime, timezone

# Import plugins
from plugins.base import registry, InferenceInput, InferenceOutput, FusionInput, FusionOutput
from plugins.base.accelerator import cuda_device_available, rocm_device_available
from plugins.base.model_manager import ModelManager
from plugins.breath import register_breath_plugin
from plugins.cxr import register_cxr_plugin
from plugins.radiograph import read_radiograph
from plugins.spirometry import register_spirometry_plugin
from plugins.spirometry.device import (
    CaptureSettings,
    SpirometerCapture,
    probe_device,
)
from plugins.fusion import register_fusion_plugin
from plugins.fhir_export import export_fhir_from_stethos
from plugins.uncertainty import create_breath_uq, create_cxr_uq, create_spirometry_uq
from plugins.ct_emphysema.plugin import register_ct_emphysema_plugin
from plugins.sleep_staging.plugin import register_sleep_staging_plugin
from plugins.ct_quant.plugin import register_ct_quant_plugin
from plugins.adherence.plugin import register_adherence_plugin
from plugins.prognostication.plugin import register_prognostication_plugin
from plugins.classical_cv.plugin import register_classical_cv_plugin
from api.database import get_database
from api.lifecycle import install_parent_death_signal, start_parent_watchdog, watch_requested
from api.operators import OperatorGuard, identity_store, require_operator
from api.session import SessionGuard, load_token
from clinical import compute as compute_clinical_score
from clinical import registry as clinical_score_registry
from clinical.evidence import (
    DISTRIBUTIONS,
    INSTRUMENT_RIGHTS,
    PANELS,
    commercial_blocked_panels,
    panel_evidence,
)
from clinical.provenance import fingerprint, score_provenance

#: The distribution this build was made for.
#:
#: ``research`` is the default and ships every panel. ``commercial`` is
#: the build a company sells, and it refuses the panels whose training
#: data carries a non-commercial or a no-redistribution licence, because
#: the weights of those panels may not be shipped in it.
DISTRIBUTION = str(os.environ.get("STETHOS_DISTRIBUTION", "research")).strip().lower()
if DISTRIBUTION not in DISTRIBUTIONS:
    DISTRIBUTION = "research"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Stethos Sidecar API",
    version="0.4.0",
    description="Local multimodal respiratory ML API"
)

#: The origins the sidecar answers to.
#:
#: The browser preview of the app is a vite dev server, and the same
#: address can be reached under three different names: ``localhost``,
#: ``127.0.0.1`` and ``[::1]``.  The browser sends the origin it used,
#: and a CORS policy that lists only one of them refuses the other two
#: with *"No 'Access-Control-Allow-Origin' header"* - which is how the
#: preview looked broken on the IPv4 loopback while it worked on
#: ``localhost``.
#:
#: The packaged app does not use HTTP at all: it reaches the sidecar
#: through the Tauri bridge, and the two webview origins are listed for
#: the case where the app loads something over HTTP.
ALLOWED_ORIGINS = [
    # The vite dev server of the browser preview, under every name it
    # can be reached by.
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://[::1]:1420",
    # The sidecar's own address.
    "http://localhost:8765",
    "http://127.0.0.1:8765",
    "http://[::1]:8765",
    # The Tauri shell.
    "tauri://localhost",
    # The Windows webview uses this origin, the macOS and Linux ones
    # the tauri:// one above.
    "http://tauri.localhost",
]

# The guard goes in **before** the CORS middleware, so that the CORS
# middleware is the outer one: it answers the preflight of the browser
# (which carries no credentials) and adds its headers to the refusal of
# the guard.
app.add_middleware(SessionGuard, allowed_origins=ALLOWED_ORIGINS)

# The operator middleware reads the token of the unlocked workstation
# and puts the person it belongs to in the context of the request.  It
# is **inside** the session guard: a request that does not carry the
# session token of the app never reaches it, so the sidecar answers
# only the app, and the operator is a second lock on top of the first.
app.add_middleware(OperatorGuard)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Device setup. Every shipped model runs through ONNX Runtime, so the
# "device" is the execution provider: the CUDA provider on an NVIDIA
# machine, the ROCm provider on an AMD one, the CPU provider everywhere
# else. A device request can pin this down to a specific provider
# ("cuda" | "rocm" | "cpu"); "auto" (or unset) takes the best available.
DEVICE_OVERRIDE: Optional[str] = None


def _available_providers() -> List[str]:
    """The ONNX Runtime execution providers this build offers."""
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # pragma: no cover - onnxruntime is a hard dependency
        return ["CPUExecutionProvider"]


def _pick_device(override: Optional[str] = None) -> str:
    """The execution provider the models should run on.

    The provider has to be **usable**, not merely compiled in. The
    CUDA build of the sidecar offers the CUDA provider on a machine
    with no NVIDIA card, and asking for it there makes ONNX Runtime
    load the provider library, fail the device query and fall back to
    the CPU. The fallback works, but the answer the app shows would be
    a device that does not exist. The driver is asked instead.
    """
    available = _available_providers()
    if (
        override == "cuda"
        and "CUDAExecutionProvider" in available
        and cuda_device_available()
    ):
        return "cuda"
    if (
        override == "rocm"
        and "ROCMExecutionProvider" in available
        and rocm_device_available()
    ):
        return "rocm"
    if override == "cpu":
        return "cpu"
    # auto: best available accelerator, cpu as the floor
    if "CUDAExecutionProvider" in available and cuda_device_available():
        return "cuda"
    if "ROCMExecutionProvider" in available and rocm_device_available():
        return "rocm"
    return "cpu"


def _gpu_info() -> Dict[str, Any]:
    """What the machine's GPU is, without the torch runtime.

    ``nvidia-smi`` is the only tool that answers this on a machine that
    has no torch installed, and it is present wherever the CUDA
    execution provider is.
    """
    import subprocess

    info: Dict[str, Any] = {"name": None, "memory_total_mb": 0}
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            name, _, memory = result.stdout.strip().splitlines()[0].partition(",")
            info["name"] = name.strip()
            info["memory_total_mb"] = int(float(memory.strip()))
    except Exception:
        pass
    return info


DEVICE = _pick_device(DEVICE_OVERRIDE)
logger.info(f"Using execution provider: {DEVICE}")

# Model paths. When frozen by PyInstaller the weights are unpacked next to the
# bundled entry point inside ``sys._MEIPASS``; in a source checkout they live in
# ``python/models``. Probe both instead of trusting ``__file__``'s shape, which
# differs between one-file and one-dir bundles.
def _resolve_model_dir() -> Path:
    candidates = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "models")
        candidates.append(Path(sys.executable).resolve().parent / "models")
    candidates.append(Path(__file__).resolve().parent.parent / "models")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[-1]


MODEL_DIR = _resolve_model_dir()
try:
    MODEL_DIR.mkdir(exist_ok=True)
except OSError:
    # Installed bundles live in read-only locations (e.g. /usr/lib/stethos).
    pass

# Register all plugins. The four legacy models (breath, chest X-ray
# classifier and segmenter, spirometry) and the fusion head run through
# ONNX Runtime like every other model; they are registered only when the
# model file is installed.
#
# The model key is looked up per family: when a model is re-trained, the
# new graph is installed next to the old one and the sidecar takes the
# newest one it finds.
MODEL_MANAGER = ModelManager(MODEL_DIR, vram_budget_gb=10.0, idle_ttl_seconds=300.0)


def _model_key(family: str) -> Optional[str]:
    """The key of the newest installed model of a family."""
    info = MODEL_MANAGER.registry.latest(family)
    return info.key if info is not None else None


_breath_key = _model_key("breath")
if _breath_key is not None:
    register_breath_plugin(model_key=_breath_key, model_manager=MODEL_MANAGER)
else:
    logger.info("the breath model is not installed - plugin not registered")

_classifier_key = _model_key("cxr_classifier")
_segmenter_key = _model_key("cxr_segmenter")
if _classifier_key is not None and _segmenter_key is not None:
    register_cxr_plugin(
        classifier_key=_classifier_key,
        segmenter_key=_segmenter_key,
        model_manager=MODEL_MANAGER,
    )
else:
    logger.info("the chest X-ray models are not installed - plugin not registered")

_spirometry_key = _model_key("spirometry")
if _spirometry_key is not None:
    register_spirometry_plugin(
        model_key=_spirometry_key, model_manager=MODEL_MANAGER
    )
else:
    logger.info("the spirometry model is not installed - plugin not registered")

_fusion_key = _model_key("fusion")
if _fusion_key is not None:
    register_fusion_plugin(model_key=_fusion_key, model_manager=MODEL_MANAGER)
else:
    logger.info("the fusion model is not installed - plugin not registered")

# Register new plugins

# CT emphysema / sleep staging / CT quantitative analysis (ONNX) - registered
# only when the model file is installed.
_emphysema_key = _model_key("ct_emphysema")
if _emphysema_key is not None:
    register_ct_emphysema_plugin(model_key=_emphysema_key, model_manager=MODEL_MANAGER)
else:
    logger.info("the CT emphysema model is not installed - plugin not registered")

_sleep_key = _model_key("sleep_staging")
if _sleep_key is not None:
    register_sleep_staging_plugin(model_key=_sleep_key, model_manager=MODEL_MANAGER)
else:
    logger.info("the sleep staging model is not installed - plugin not registered")

_ct_quant_key = _model_key("ct_quant")
if _ct_quant_key is not None:
    register_ct_quant_plugin(model_key=_ct_quant_key, model_manager=MODEL_MANAGER)
else:
    logger.info("the CT quantitative model is not installed - plugin not registered")

_adherence_key = _model_key("adherence")
_technique_key = _model_key("adherence_technique")
if _adherence_key is not None and _technique_key is not None:
    register_adherence_plugin(
        model_key=_adherence_key,
        technique_model_key=_technique_key,
        model_manager=MODEL_MANAGER,
    )
else:
    logger.info("the adherence models are not installed - plugin not registered")

_prognostication_key = _model_key("prognostication")
if _prognostication_key is not None:
    register_prognostication_plugin(
        model_key=_prognostication_key, model_manager=MODEL_MANAGER
    )
else:
    logger.info("the prognostication model is not installed - plugin not registered")

# The classical CV plugin has no weights, so it is always available: it is
# the replacement for the three CT models that did not fit into 12 GB of
# VRAM (nodules, airways and pulmonary embolism).
register_classical_cv_plugin()

# Register uncertainty quantifiers
breath_uq = create_breath_uq()
cxr_uq = create_cxr_uq()
spirometry_uq = create_spirometry_uq()

# Load models on startup. Plugins marked as lazy (ONNX backed) stay unloaded
# until their first request so the GPU is not filled at boot.
@app.on_event("startup")
async def load_models():
    # The session token is read once, here, so that the first request
    # does not pay for it and so that a missing token file is written
    # before anything answers.
    logger.info("sidecar session token ready")
    load_token()

    # The sidecar leaves when the app that started it is gone.  Only
    # the launcher that can keep the sidecar as its child asks for it.
    if watch_requested():
        install_parent_death_signal()
        start_parent_watchdog()
        logger.info("the sidecar will leave when its parent does")

    for name in list(registry._plugins):
        plugin = registry.get(name)
        if getattr(plugin, "lazy", False):
            logger.info("plugin %s stays lazy until first use", name)
            continue
        registry.load(name, DEVICE)


@app.on_event("shutdown")
async def unload_models():
    for name in registry._plugins:
        registry.unload(name)
    MODEL_MANAGER.unload_all()

# Request/Response models
class InferenceRequest(BaseModel):
    modality: str
    #: A file on this machine.  Empty when the data travels inline.
    input_path: str = ""
    #: The data itself, for the modalities whose input is a record
    #: rather than a file - the live spirometry session, for instance,
    #: which the front end has just measured and does not want to write
    #: to disk before it can be interpreted.
    data: Optional[Any] = None
    options: Dict[str, Any] = {}
    patient_id: Optional[str] = None
    study_id: Optional[str] = None

class FusionRequest(BaseModel):
    modalities: Dict[str, Any]  # modality_name -> InferenceOutput dict
    patient_context: Optional[Dict[str, Any]] = None
    fusion_options: Dict[str, Any] = {}

class ExportRequest(BaseModel):
    format: str  # "pdf", "dicom-sr", "fhir", "json"
    data: Dict[str, Any]
    output_path: str

class ModelDownloadRequest(BaseModel):
    model: str


class RadiographRequest(BaseModel):
    #: A radiograph on this machine.  The viewer reads it; it does not
    #: run a model on it.
    input_path: str = ""
    #: The bytes of the radiograph, for the caller that holds the file
    #: and not a path to it.  The browser preview of the app is that
    #: caller.
    input_base64: str = ""
    #: The name of the file, so that the sidecar knows what it is
    #: looking at.  A DICOM file says so in its own header, and a
    #: picture does not.
    file_name: str = ""
    #: The window the reader chose.  Absent means the window of the
    #: DICOM header, or the whole range of the pixels of a file that is
    #: not a DICOM.
    window: Optional[Dict[str, float]] = None

# ---------------------------------------------------------------------------
# The patient record store (W2-01, W2-02, W2-03)
#
# The app keeps the patient registry in the browser profile. The record
# store is the copy that belongs to the machine: a SQLite file in the
# data directory of the platform, written by the sidecar. It is the
# place a clinic's patients live, and it is the place the audit trail
# is written.
# ---------------------------------------------------------------------------


class PatientRequest(BaseModel):
    patient_id: str
    age: Optional[int] = None
    sex: Optional[str] = None
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None
    bmi: Optional[float] = None
    medications: Optional[List[str]] = None
    allergies: Optional[List[str]] = None
    comorbidities: Optional[List[str]] = None


class StudyRequest(BaseModel):
    id: Optional[str] = None
    patient_id: str
    encounter_id: Optional[str] = None
    modality: str
    performed_at: Optional[str] = None
    source: Optional[str] = None
    summary: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    #: The duration of the run in milliseconds. It is a float and not an
    #: int: the front end measures the time itself and a run of 0.4 ms
    #: is a run, not an error.
    duration_ms: Optional[float] = None


class ObservationRequest(BaseModel):
    patient_id: str
    study_id: Optional[str] = None
    encounter_id: Optional[str] = None
    code: str
    display: Optional[str] = None
    value: Optional[float] = None
    unit: Optional[str] = None
    #: False when the value is the estimate of a model and not a
    #: measurement. The column exists because the distinction is the
    #: one the whole project is about.
    measured: bool = True
    observed_at: Optional[str] = None
    interpretation: Optional[str] = None


class ReportRequest(BaseModel):
    id: Optional[str] = None
    patient_id: str
    study_id: Optional[str] = None
    kind: str = "json"
    path: Optional[str] = None
    sha256: Optional[str] = None


class CarePlanRequest(BaseModel):
    """The care plan of a patient, as the clinician wrote it.

    The plan states clinical intent, and the app does not invent intent:
    the text is the clinician's, and the store keeps it as it is.
    """

    #: The identifier of the plan. A plan that is written again keeps
    #: its identifier, so that the export carries one plan and not two.
    id: Optional[str] = None
    #: What is going to be done. It has to be there: a plan without an
    #: intent is not a plan.
    intent: str
    title: Optional[str] = None
    #: Who wrote it.
    author: Optional[str] = None
    #: ``active``, ``completed``, ``revoked`` — the status of the plan.
    status: str = "active"
    study_id: Optional[str] = None
    encounter_id: Optional[str] = None


class VisitNoteRequest(BaseModel):
    """The visit note of a patient, as the clinician wrote it.

    The note is the clinician's own text. The app stores it as it is
    and prints it; it never drafts, completes or paraphrases one.
    """

    #: The identifier of the note. A note that is written again keeps
    #: its identifier, so that the export carries one note and not two.
    id: Optional[str] = None
    #: The text of the note. It has to be there: a note without a text
    #: is not a note.
    body: str
    #: A title for the note - what the visit was.
    title: Optional[str] = None
    #: Who wrote it.
    author: Optional[str] = None
    #: The moment it was signed. A note that is not signed is a draft,
    #: and the record says so.
    signed_at: Optional[str] = None
    study_id: Optional[str] = None
    encounter_id: Optional[str] = None


class ClinicalScoreComputeRequest(BaseModel):
    """The inputs of one score, as the form in the app collected them."""

    inputs: Dict[str, Any]


class ClinicalScoreSaveRequest(BaseModel):
    """A score the clinician asked to keep in the record.

    The result is computed by the sidecar from ``inputs``; the caller
    cannot send a result of its own, so the record can never hold a
    number that the published rule did not produce.
    """

    score_id: str
    inputs: Dict[str, Any]
    study_id: Optional[str] = None
    author: Optional[str] = None
    id: Optional[str] = None


# Health check
@app.get("/health")
async def health_check():
    gpu = _gpu_info()
    providers = _available_providers()
    try:
        from api.crypto import encryption_state

        encryption = encryption_state(get_database().path)
    except Exception as exc:  # noqa: BLE001 - the health answer still happens
        encryption = {"encrypted": False, "error": str(exc)}
    try:
        # The chain of the audit trail is checked on every health answer,
        # so a deployment knows that its trail is whole without having to
        # ask for it.
        audit = get_database().audit_chain_is_intact()
    except Exception as exc:  # noqa: BLE001 - the health answer still happens
        audit = {"intact": False, "error": str(exc)}
    try:
        # Whether the workstation is locked.  A workstation that has
        # never been unlocked is usable and says so.
        store = identity_store()
        operators = store.list()
        locked = bool(operators)
    except Exception as exc:  # noqa: BLE001 - the health answer still happens
        locked = False
        operators = []
    return {
        "status": "healthy",
        "version": app.version,
        "device": DEVICE,
        "device_override": DEVICE_OVERRIDE,
        "distribution": DISTRIBUTION,
        "commercial_blocked_panels": commercial_blocked_panels(DISTRIBUTION),
        "execution_providers": providers,
        "encryption": encryption,
        "audit_chain": audit,
        "workstation_locked": locked,
        "operators": [operator.display_name for operator in operators],
        "cuda_available": (
            "CUDAExecutionProvider" in providers and cuda_device_available()
        ),
        "rocm_available": (
            "ROCMExecutionProvider" in providers and rocm_device_available()
        ),
        "gpu_name": gpu["name"],
        "gpu_memory_total_mb": gpu["memory_total_mb"],
        "loaded_plugins": [name for name, loaded in registry._loaded.items() if loaded],
        "available_plugins": [p.name for p in registry.list_plugins()],
        "onnx_models_loaded": MODEL_MANAGER.loaded,
        "estimated_vram_mb": round(MODEL_MANAGER.estimated_vram_mb, 1),
        "vram_budget_mb": round(MODEL_MANAGER.vram_budget_bytes / (1024**2), 1),
    }


class DeviceRequest(BaseModel):
    # "auto" | "cuda" | "rocm" | "cpu" - re-loads every plugin on the new provider
    device: str


# -- the lock of the workstation --------------------------------------------


class OperatorSetupRequest(BaseModel):
    """The first operator of the workstation."""

    display_name: str
    pin: str
    role: str = "clinician"


class OperatorLoginRequest(BaseModel):
    """An unlock of the workstation."""

    operator_id: str
    pin: str


@app.get("/session/operators")
async def list_operators():
    """Every operator of this workstation.

    The answer carries no secret: no hash and no salt.  A list of
    names is enough for the app to show who may unlock the machine.
    """
    store = identity_store()
    return {
        "locked": store.has_operators(),
        "operators": [operator.as_dict() for operator in store.list()],
    }


@app.post("/session/setup")
async def setup_operator(request: OperatorSetupRequest):
    """Create the first operator of the workstation.

    Only the **first** operator may be created this way.  After that
    the endpoint refuses, because a workstation that anybody may lock
    is not locked at all.  A new operator is added by an operator who
    is already signed in.
    """
    store = identity_store()
    if store.has_operators():
        raise HTTPException(
            status_code=409,
            detail=(
                "this workstation already has an operator. Ask the "
                "operator who is signed in to add the next one."
            ),
        )
    try:
        operator = store.create(
            display_name=request.display_name,
            pin=request.pin,
            role=request.role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    session = store.issue(operator.id)
    return {"operator": operator.as_dict(), **session}


@app.post("/session/login")
async def login_operator(request: OperatorLoginRequest):
    """Unlock the workstation.

    The identification number is checked against the stored hash.  A
    wrong one gives the same answer as an unknown operator, so that the
    answer does not say which of the two it was.
    """
    store = identity_store()
    if not store.has_operators():
        raise HTTPException(
            status_code=409,
            detail="this workstation has no operator yet",
        )
    if not store.verify(request.operator_id, request.pin):
        raise HTTPException(status_code=401, detail="the identification number is wrong")
    operator = store.get(request.operator_id)
    if operator is None:
        raise HTTPException(status_code=401, detail="the identification number is wrong")
    store.touch(operator.id)
    session = store.issue(operator.id)
    return {"operator": operator.as_dict(), **session}


@app.post("/session/operators")
async def add_operator(request: OperatorSetupRequest, http_request: Request):
    """Add another operator.  Only a signed-in operator may do it."""
    require_operator(http_request)
    store = identity_store()
    try:
        operator = store.create(
            display_name=request.display_name,
            pin=request.pin,
            role=request.role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"operator": operator.as_dict()}


@app.get("/session/whoami")
async def whoami(http_request: Request):
    """Who is signed in, if anybody."""
    operator_id = getattr(http_request.state, "operator_id", None)
    if not operator_id:
        return {"operator": None, "locked": identity_store().has_operators()}
    store = identity_store()
    operator = store.get(str(operator_id))
    return {
        "operator": operator.as_dict() if operator else None,
        "locked": store.has_operators(),
    }


@app.post("/device")
async def set_device(request: DeviceRequest):
    global DEVICE_OVERRIDE, DEVICE
    if request.device not in ("auto", "cuda", "rocm", "cpu"):
        raise HTTPException(status_code=400, detail=f"unknown device: {request.device}")
    target = _pick_device(request.device if request.device != "auto" else None)
    if str(target) == str(DEVICE) and request.device == DEVICE_OVERRIDE:
        return await health_check()
    logger.info(f"Switching execution provider {DEVICE} -> {target} (requested: {request.device})")
    for name in list(registry._plugins):
        registry.unload(name)
    MODEL_MANAGER.unload_all()
    # The GPU is not used at all when the CPU provider is selected, and
    # the CUDA/ROCm providers are only tried when they are wanted.
    MODEL_MANAGER.prefer_cuda = target in ("cuda", "rocm")
    MODEL_MANAGER.only_cuda = target == "cuda"
    MODEL_MANAGER.only_rocm = target == "rocm"
    DEVICE_OVERRIDE = request.device
    DEVICE = target
    for name in list(registry._plugins):
        registry.load(name, DEVICE)
    return await health_check()

# ---------------------------------------------------------------------------
# Spirometry devices
#
# The sidecar owns the serial port and hands the samples to the front end
# over server-sent events.  Everything happens on the machine; nothing
# leaves it.
# ---------------------------------------------------------------------------

#: The capture that is running, if any.
SPIROMETER_CAPTURE: Optional["SpirometerCapture"] = None


class SpirometerStartRequest(BaseModel):
    port: str = "demo"
    baud: int = 9600
    #: The index of the flow in the line.  ``None`` means "guess": a
    #: line with one number is the flow, a line with two numbers is the
    #: timestamp and the flow.  It has to be optional - the front end
    #: sends ``null`` when the technician did not set a column, and a
    #: request that answered "422" for that would have made the device
    #: path unusable with the default settings.
    column: Optional[int] = None
    pattern: Optional[str] = None
    scale: float = 1.0
    sample_rate: float = 100.0
    label: str = ""


class SpirometerProbeRequest(BaseModel):
    """The settings of the device check."""

    port: str = "demo"
    baud: int = 9600
    column: Optional[int] = None
    pattern: Optional[str] = None
    scale: float = 1.0
    sample_rate: float = 100.0
    seconds: float = 3.0


@app.get("/spirometry/ports")
async def spirometry_ports():
    """The serial ports of this machine, plus the synthetic test signal."""
    return {"ports": SpirometerCapture.list_ports()}


@app.post("/spirometry/probe")
async def spirometry_probe(request: SpirometerProbeRequest):
    """Read the device for a few seconds and report what it sent.

    The technician checks the device before the patient blows into it:
    the answer says how many lines arrived, how many of them carried a
    flow and what the lines looked like, so the flow column, the unit
    factor and the baud rate can be set from what the device really
    sends.  Nothing is analysed and nothing is stored.
    """
    settings = CaptureSettings(
        port=request.port,
        baud=request.baud,
        column=request.column,
        pattern=request.pattern,
        scale=request.scale,
        sample_rate=request.sample_rate,
    )
    try:
        return probe_device(settings, seconds=request.seconds)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/spirometry/start")
async def spirometry_start(request: SpirometerStartRequest):
    global SPIROMETER_CAPTURE
    if SPIROMETER_CAPTURE is not None and SPIROMETER_CAPTURE.running:
        raise HTTPException(status_code=409, detail="a capture is already running")
    settings = CaptureSettings(
        port=request.port,
        baud=request.baud,
        column=request.column,
        pattern=request.pattern,
        scale=request.scale,
        sample_rate=request.sample_rate,
        label=request.label,
    )
    capture = SpirometerCapture(settings=settings)
    try:
        info = capture.start(settings)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    SPIROMETER_CAPTURE = capture
    logger.info(
        "spirometry capture started on %s at %d baud", request.port, request.baud
    )
    return info


@app.post("/spirometry/stop")
async def spirometry_stop():
    global SPIROMETER_CAPTURE
    if SPIROMETER_CAPTURE is not None:
        SPIROMETER_CAPTURE.stop()
        SPIROMETER_CAPTURE = None
    return {"stopped": True}


@app.get("/spirometry/stream")
async def spirometry_stream():
    """The samples of the running capture, as server-sent events."""
    capture = SPIROMETER_CAPTURE
    if capture is None:
        raise HTTPException(status_code=409, detail="no capture is running")

    async def events():
        loop = asyncio.get_running_loop()
        iterator = capture.stream()
        while True:
            item = await loop.run_in_executor(None, _next_or_none, iterator)
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _next_or_none(iterator):
    """The next item of the blocking generator, or None when it is done."""
    try:
        return next(iterator)
    except StopIteration:
        return None


# List available models
@app.get("/models")
async def list_models():
    blocked = commercial_blocked_panels(DISTRIBUTION)
    return {
        "plugins": [
            {
                "name": p.name,
                "display_name": p.display_name,
                "version": p.version,
                "description": p.description,
                "input_types": p.input_types,
                "output_types": p.output_types,
                "gpu_memory_mb": p.gpu_memory_mb,
                "loaded": registry.is_loaded(p.name),
                "evidence": panel_evidence(p.name).as_dict(),
                "allowed_in_distribution": p.name not in blocked,
            }
            for p in registry.list_plugins()
        ],
        "onnx_models": MODEL_MANAGER.status(),
        "distribution": DISTRIBUTION,
    }


@app.get("/evidence")
async def list_evidence():
    """What every feature of the app is, and what may be done with it.

    The front end reads this to keep the deterministic rules, the
    validated models, the experimental models and the untrained head
    apart on screen, and to print the licence of the training data next
    to the panel that carries it.

    The licence registry and the regulatory map travel with it, so that
    a deployment can read the position of every feature without opening
    a document that may be out of date.
    """
    blocked = commercial_blocked_panels(DISTRIBUTION)
    from compliance import licences as licence_registry
    from compliance import regulatory as regulatory_registry

    return {
        "distribution": DISTRIBUTION,
        "distribution_meaning": DISTRIBUTIONS[DISTRIBUTION]["meaning"],
        "blocked_panels": blocked,
        "panels": {
            name: evidence.as_dict() for name, evidence in PANELS.items()
        },
        "instruments": {
            "level": "published_rule",
            "rights": INSTRUMENT_RIGHTS,
        },
        "licences": {
            item.id: item.as_dict() for item in licence_registry.records()
        },
        "redistribution_blocked": licence_registry.redistribution_blocked(DISTRIBUTION),
        "permission_required": licence_registry.permission_required(),
        "regulatory": {
            item.id: item.as_dict() for item in regulatory_registry.records()
        },
        "regulatory_summary": regulatory_registry.summary(),
        "build": fingerprint(),
    }


def _assert_panel_allowed(modality: str) -> None:
    """Refuse a panel whose licence does not allow this distribution.

    The block is on the panel, because the licence of the training data
    travels with the weights and not with the code.
    """
    blocked = commercial_blocked_panels(DISTRIBUTION)
    if modality not in blocked:
        return
    evidence = panel_evidence(modality)
    raise HTTPException(
        status_code=403,
        detail=(
            f"The {modality} panel may not run in a {DISTRIBUTION} distribution. "
            f"The training data of that panel carries the licence "
            f"'{evidence.licence}', which does not allow redistribution, so its "
            f"weights may not be shipped in this build. Read the evidence of "
            f"the panel at /evidence, or run a research distribution."
        ),
    )

# Single modality inference
def _with_demographics(options: Dict[str, Any], patient_id: Optional[str]) -> Dict[str, Any]:
    """Add the demographics of the patient to the options of a request.

    The reference equations of the pulmonary function report need the
    age, the sex and the height of the patient. The record store holds
    them; the request does not have to carry them, because a caller
    that got them wrong would quietly compute the wrong reference
    value.

    The options that came with the request are never overwritten: a
    caller may send a different ethnicity on purpose, and the
    ethnicity is not in the patient record.

    The patient may also be named in the options instead of in the
    field of the request - the app puts it there, because the native
    path and the sidecar path carry the same options. The two are the
    same patient, and the id of the options wins only when the request
    does not name one.
    """
    enriched = dict(options or {})
    patient_key = patient_id or enriched.get("patient_id")
    if patient_key and "patient_demographics" not in enriched:
        patient = get_database().get_patient(patient_key)
        if patient:
            enriched["patient_demographics"] = {
                "age": patient.get("age"),
                "sex": patient.get("sex"),
                "height_cm": patient.get("height_cm"),
            }
    if patient_key:
        enriched["patient_id"] = patient_key
    return enriched


@app.post("/inference", response_model=Dict[str, Any])
async def run_inference(request: InferenceRequest):
    plugin = registry.get(request.modality)
    if not plugin:
        raise HTTPException(status_code=404, detail=f"Modality '{request.modality}' not found")
    _assert_panel_allowed(request.modality)

    if not registry.is_loaded(request.modality):
        success = registry.load(request.modality, DEVICE)
        if not success:
            raise HTTPException(status_code=503, detail=f"Failed to load {request.modality} model")

    input_data = InferenceInput(
        modality=request.modality,
        data_path=request.input_path,
        data=request.data,
        options=_with_demographics(request.options, request.patient_id),
        patient_id=request.patient_id,
        study_id=request.study_id,
    )
    output = plugin.run_inference(input_data)
    return output.model_dump()

# File upload + inference
@app.post("/inference/upload")
async def run_inference_upload(
    modality: str = Form(...),
    file: UploadFile = File(...),
    options: str = Form("{}"),
    patient_id: Optional[str] = Form(None),
    study_id: Optional[str] = Form(None)
):
    plugin = registry.get(modality)
    if not plugin:
        raise HTTPException(status_code=404, detail=f"Modality '{modality}' not found")
    _assert_panel_allowed(modality)

    if not registry.is_loaded(modality):
        success = registry.load(modality, DEVICE)
        if not success:
            raise HTTPException(status_code=503, detail=f"Failed to load {modality} model")

    # Save uploaded file
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        options_dict = json.loads(options)
        input_data = InferenceInput(
            modality=modality,
            data_path=tmp_path,
            options=_with_demographics(options_dict, patient_id),
            patient_id=patient_id,
            study_id=study_id
        )
        output = plugin.run_inference(input_data)
        return output.model_dump()
    finally:
        Path(tmp_path).unlink(missing_ok=True)

# The radiograph viewer
#
# The viewer reads a radiograph and shows its pixels.  No model runs
# here, so this route is not a panel and the research switch does not
# gate it: there is nothing in the answer that was inferred from the
# image.
@app.post("/image/radiograph")
async def read_radiograph_image(request: RadiographRequest):
    """Read a radiograph for the viewer and return it windowed.

    The answer carries the window that was applied and where it came
    from, so the panel never shows a picture without saying how it was
    made.
    """
    try:
        if request.input_base64:
            try:
                raw = base64.b64decode(request.input_base64, validate=True)
            except Exception as error:
                raise ValueError(f"the file did not arrive intact: {error}") from error
            return read_radiograph(
                data=raw,
                name=request.file_name,
                window=request.window,
            )
        if not request.input_path:
            raise ValueError("the request carries neither a path nor the bytes of a file")
        return read_radiograph(request.input_path, window=request.window)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.warning("the radiograph could not be read: %s", error)
        raise HTTPException(
            status_code=500,
            detail=f"the radiograph could not be read: {error}",
        ) from error

# Fusion inference
@app.post("/fusion", response_model=Dict[str, Any])
async def run_fusion(request: FusionRequest):
    fusion_plugin = registry.get("fusion")
    if not fusion_plugin:
        raise HTTPException(status_code=404, detail="Fusion plugin not found")
    _assert_panel_allowed("fusion")

    if not registry.is_loaded("fusion"):
        success = registry.load("fusion", DEVICE)
        if not success:
            raise HTTPException(status_code=503, detail="Failed to load fusion model")

    # Convert dict inputs to FusionInput
    modalities = {}
    for name, output_dict in request.modalities.items():
        try:
            modalities[name] = InferenceOutput(**output_dict)
        except Exception as e:
            logger.warning(f"Failed to parse modality {name}: {e}")

    fusion_input = FusionInput(
        modalities=modalities,
        patient_context=request.patient_context,
        fusion_options=request.fusion_options
    )

    output = fusion_plugin.run_fusion(fusion_input)
    return output.model_dump()

# Export report
@app.post("/export")
async def export_report(request: ExportRequest, http_request: Request):
    """Write a report to a file and say where it went.

    The export carries the data of a patient out of the app and onto
    the disk, in a file that the encryption of the record does not
    cover.  It therefore asks for the operator the same way every other
    write of patient data does: a locked workstation does not export.
    """
    require_operator(http_request)
    # Delegate to Python export utilities
    from plugins.export import export_report
    try:
        path = export_report(request.format, request.data, request.output_path)
        return {"path": path, "success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Download model
# NOTE: model downloads are intentionally disabled. Stethos is a local-only
# product: every model ships inside the installer and the sidecar never talks
# to a model hub. There is no endpoint that can reach the network.
@app.post("/models/download")
async def download_model(request: ModelDownloadRequest):
    raise HTTPException(
        status_code=410,
        detail=(
            "Model downloads are disabled: Stethos is fully local. Every model "
            "ships with the installer. Use /models to list what is installed."
        ),
    )


# The longitudinal trajectory predictor and the 3D chest X-ray segmenter
# were removed. Neither ever had a trained checkpoint, so both ran with
# their initial weights and returned a forecast with a confidence
# interval that meant nothing. A random-weight model in a clinical
# workstation is worse than no model, and the rule of this project is
# that every shipped model is trained in-house on public data.
#
# Uncertainty quantification endpoints
class UQCalibrationRequest(BaseModel):
    modality: str  # breath, cxr, spirometry
    logits: List[List[float]]
    labels: List[int]


@app.post("/uq/calibrate")
async def calibrate_uq(request: UQCalibrationRequest):
    """Calibrate uncertainty quantifier."""
    uq_map = {"breath": breath_uq, "cxr": cxr_uq, "spirometry": spirometry_uq}
    uq = uq_map.get(request.modality)
    if not uq:
        raise HTTPException(status_code=404, detail=f"UQ not available for {request.modality}")

    import numpy as np

    result = uq.calibrate(
        np.asarray(request.logits, dtype=np.float64),
        np.asarray(request.labels, dtype=np.int64),
    )
    return result


class UQPredictRequest(BaseModel):
    modality: str
    logits: List[List[float]]


@app.post("/uq/predict")
async def predict_with_uq(request: UQPredictRequest):
    """Predict with uncertainty quantification."""
    uq_map = {"breath": breath_uq, "cxr": cxr_uq, "spirometry": spirometry_uq}
    uq = uq_map.get(request.modality)
    if not uq:
        raise HTTPException(status_code=404, detail=f"UQ not available for {request.modality}")

    import numpy as np

    result = uq.predict_with_uncertainty(np.asarray(request.logits, dtype=np.float64))
    return result


# FHIR + CDS Hooks export
class FHIRExportRequest(BaseModel):
    patient_id: str
    modality_results: Dict[str, Any]
    fusion_result: Optional[Dict[str, Any]] = None
    patient_context: Optional[Dict[str, Any]] = None
    output_path: Optional[str] = None
    #: The care plan of the clinician. It is **not** written by the
    #: sidecar: the caller sends the plan it has, and when the caller
    #: sends none, the plan of the record store is used.
    care_plan: Optional[Dict[str, Any]] = None
    #: The clinical scores of the record. They are derived values; the
    #: bundle carries them with the citation of their rule.
    clinical_scores: Optional[List[Dict[str, Any]]] = None


@app.post("/export/fhir")
async def export_fhir(request: FHIRExportRequest, http_request: Request):
    """Export results as FHIR Bundle + CDS Hooks.

    The bundle carries the patient, the care plan, the scores and the
    results, so it is an export of patient data and it asks for the
    operator like every other write of patient data.
    """
    require_operator(http_request)
    try:
        # The demographics come from the record of the machine when the
        # caller does not send them: the bundle has to carry the patient
        # the reports point at, and the record store is where the
        # patient lives.
        context = request.patient_context
        if context is None:
            try:
                stored = get_database().get_patient(request.patient_id)
            except Exception:
                stored = None
            context = stored if stored else None

        # The care plan comes from the record of the machine when the
        # caller does not send one. A plan that was never written is
        # **not** invented here: the bundle then carries no CarePlan.
        plan = request.care_plan
        if plan is None:
            try:
                plan = get_database().latest_care_plan(request.patient_id)
            except Exception:
                plan = None

        # The scores come from the record when the caller sends none.
        # A patient without a score gets a bundle without a score.
        scores = request.clinical_scores
        if scores is None:
            try:
                scores = get_database().list_clinical_scores(request.patient_id)
            except Exception:
                scores = []

        result = export_fhir_from_stethos(
            request.patient_id,
            request.modality_results,
            request.fusion_result,
            context,
            request.output_path,
            care_plan=plan,
            clinical_scores=scores,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# The patient record store
# ---------------------------------------------------------------------------


@app.get("/patients")
async def list_patients():
    """Every patient of the record store."""
    try:
        return {"patients": get_database().list_patients()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/patients")
async def save_patient(request: PatientRequest, http_request: Request):
    """Write a patient — the record of a person, not of a visit."""
    require_operator(http_request)
    try:
        # Only the fields the caller actually sent are written: a
        # partial update must not erase the rest of the record.
        patient = get_database().upsert_patient(
            request.model_dump(exclude_unset=True)
        )
        return {"patient": patient}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/patients/{patient_id}")
async def get_patient(patient_id: str):
    """One patient, with their studies, measurements and exports."""
    database = get_database()
    patient = database.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"no patient {patient_id}")
    return {
        "patient": patient,
        "studies": database.list_studies(patient_id),
        "observations": database.list_observations(patient_id),
        "reports": database.list_reports(patient_id),
        "care_plans": database.list_care_plans(patient_id),
        "clinical_scores": database.list_clinical_scores(patient_id),
        "visit_notes": database.list_visit_notes(patient_id),
    }


@app.put("/patients/{patient_id}")
async def update_patient(
    patient_id: str, request: PatientRequest, http_request: Request
):
    """Change a patient. The identifier of the path is the identifier."""
    require_operator(http_request)
    payload = request.model_dump(exclude_unset=True)
    payload["patient_id"] = patient_id
    try:
        return {"patient": get_database().upsert_patient(payload)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/patients/{patient_id}")
async def delete_patient(patient_id: str, http_request: Request):
    """Remove a patient and everything that belongs to them."""
    require_operator(http_request)
    removed = get_database().delete_patient(patient_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"no patient {patient_id}")
    return {"deleted": patient_id}


@app.get("/patients/{patient_id}/studies")
async def list_patient_studies(patient_id: str, limit: int = 200):
    """The examinations of a patient, newest first."""
    return {"studies": get_database().list_studies(patient_id, limit)}


@app.get("/patients/{patient_id}/observations")
async def list_patient_observations(patient_id: str, code: str = "", limit: int = 2000):
    """The measurements of a patient, oldest first.

    This is the data of the timeline: the values the devices measured,
    in the order they were measured.
    """
    return {
        "observations": get_database().list_observations(
            patient_id, code or None, limit
        )
    }


@app.get("/patients/{patient_id}/timeline")
async def patient_timeline(patient_id: str):
    """Everything the record store knows about a patient, in one answer.

    The front end draws the timeline from this: the examinations on one
    axis and the measurements on the other. Nothing is computed here —
    the values are the ones that were measured.
    """
    database = get_database()
    patient = database.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"no patient {patient_id}")
    return {
        "patient": patient,
        "studies": database.list_studies(patient_id),
        "observations": database.list_observations(patient_id),
        "reports": database.list_reports(patient_id),
        "care_plans": database.list_care_plans(patient_id),
        "clinical_scores": database.list_clinical_scores(patient_id),
        "visit_notes": database.list_visit_notes(patient_id),
    }


@app.get("/patients/{patient_id}/care-plans")
async def list_patient_care_plans(patient_id: str):
    """The care plans of a patient, newest first.

    A plan is written by the clinician; the app never writes one itself.
    """
    return {"care_plans": get_database().list_care_plans(patient_id)}


@app.post("/patients/{patient_id}/care-plans")
async def save_patient_care_plan(
    patient_id: str, request: CarePlanRequest, http_request: Request
):
    """Write the care plan of a patient into the record."""
    require_operator(http_request)
    payload = request.model_dump()
    payload["patient_id"] = patient_id
    try:
        return {"care_plan": get_database().upsert_care_plan(payload)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Visit notes
#
# A visit note is **written by the clinician**. The app does not draft
# it, does not rewrite it and does not offer to complete it: a note that
# the machine wrote is a note nobody wrote. The app stores the text as
# it was typed and prints it as a document.
# ---------------------------------------------------------------------------


@app.get("/patients/{patient_id}/visit-notes")
async def list_patient_visit_notes(patient_id: str):
    """The visit notes of a patient, newest first."""
    return {"visit_notes": get_database().list_visit_notes(patient_id)}


@app.post("/patients/{patient_id}/visit-notes")
async def save_patient_visit_note(
    patient_id: str, request: VisitNoteRequest, http_request: Request
):
    """Write the visit note of a patient into the record."""
    require_operator(http_request)
    payload = request.model_dump()
    payload["patient_id"] = patient_id
    try:
        return {"visit_note": get_database().upsert_visit_note(payload)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/patients/{patient_id}/export/visit-note")
async def export_patient_visit_note(patient_id: str, http_request: Request):
    """The visit note of the patient as a printable PDF.

    The document carries the note as the clinician wrote it, and under
    it the measurements of the record as the context they were written
    in - in two separate blocks, so a reader can tell what the
    clinician said from what a device measured.

    A POST, because the request writes a file and an audit row.  The
    file leaves the encryption of the record, so the export asks for
    the operator: a locked workstation does not export.
    """
    require_operator(http_request)

    from plugins.patient_export import export_visit_note_pdf

    database = get_database()
    patient = database.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"no patient {patient_id}")
    note = database.latest_visit_note(patient_id)
    if note is None:
        raise HTTPException(
            status_code=404,
            detail=f"patient {patient_id} has no visit note",
        )
    path = _export_directory() / _export_name(patient_id, "visit-note.pdf")
    export_visit_note_pdf(
        patient,
        note,
        database.list_observations(patient_id),
        database.list_clinical_scores(patient_id),
        str(path),
    )
    _remember_export(patient_id, "visit-note", str(path))
    return FileResponse(
        str(path), media_type="application/pdf", filename=path.name
    )


# ---------------------------------------------------------------------------
# Clinical scores
# ---------------------------------------------------------------------------


@app.get("/clinical/scores")
async def clinical_scores():
    """Every score the workstation can compute, with its form.

    The front end draws the form from this answer, so the inputs of a
    score exist in one place: the rule in ``python/clinical``. A score
    that moved its cut-off would move its form with it.
    """
    return {"scores": clinical_score_registry()}


@app.post("/clinical/scores/{score_id}")
async def compute_score(score_id: str, request: ClinicalScoreComputeRequest):
    """Compute one score from the inputs. Nothing is stored here."""
    try:
        return {"result": compute_clinical_score(score_id, request.inputs)}
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no score {score_id}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/patients/{patient_id}/clinical-scores")
async def list_patient_clinical_scores(patient_id: str):
    """The scores that were computed for a patient, newest first."""
    return {"clinical_scores": get_database().list_clinical_scores(patient_id)}


@app.post("/patients/{patient_id}/clinical-scores")
async def save_patient_clinical_score(
    patient_id: str, request: ClinicalScoreSaveRequest, http_request: Request
):
    """Compute a score and keep it in the record.

    The result is always computed here, from the inputs the caller sent.
    A caller cannot write a score value of its own: a number in the
    record that the published rule did not produce would be worse than
    no number.
    """
    require_operator(http_request)
    try:
        result = compute_clinical_score(request.score_id, request.inputs)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no score {request.score_id}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # The record keeps what produced the number: the rule, the hash of
    # the rule, the citation and the values the rule actually read.
    # Six months later that is the difference between a number that can
    # be checked and a number that has to be taken on trust.
    try:
        provenance = score_provenance(request.score_id, request.inputs)
    except Exception as exc:  # noqa: BLE001 - the score is still valid
        logger.warning("the provenance of %s could not be read: %s", request.score_id, exc)
        provenance = {}

    try:
        record = get_database().add_clinical_score(
            {
                "id": request.id,
                "patient_id": patient_id,
                "study_id": request.study_id,
                "score_id": request.score_id,
                "name": result["name"],
                "inputs": request.inputs,
                "result": result,
                "author": request.author,
                "provenance": provenance,
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"clinical_score": record, "result": result, "provenance": provenance}


@app.delete("/patients/{patient_id}/clinical-scores/{record_id}")
async def delete_patient_clinical_score(
    patient_id: str, record_id: str, http_request: Request
):
    """Remove one stored score. The audit trail keeps the fact.

    A removal is a write of the record of the patient, so it asks for
    the operator the same way every other write does.
    """
    require_operator(http_request)
    database = get_database()
    record = database.get_clinical_score(record_id)
    if record is None or record.get("patient_id") != patient_id:
        raise HTTPException(status_code=404, detail=f"no score {record_id}")
    removed = database.delete_clinical_score(record_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"no score {record_id}")
    return {"deleted": record_id}


# ---------------------------------------------------------------------------
# The exports of a whole patient
# ---------------------------------------------------------------------------


def _export_directory() -> Path:
    directory = get_database().path.parent / "exports"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _export_name(patient_id: str, extension: str) -> str:
    """A name for the file of an export.

    The name carries the patient, the time and a short random token.

    The token is not decoration. The time alone has a resolution of a
    second, so two exports made within the same second would write over
    each other - and the audit trail would then describe a file whose
    content had changed underneath it, because the hash was taken when
    the first file was written.
    """
    safe = "".join(
        character if character.isalnum() or character in ("-", "_", ".") else "-"
        for character in patient_id
    ).strip("-") or "patient"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    token = uuid.uuid4().hex[:8]
    return f"stethos-{safe}-record-{stamp}-{token}.{extension}"


def _patient_records(patient_id: str):
    """The six lists every patient export is built from."""
    database = get_database()
    patient = database.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"no patient {patient_id}")
    return (
        patient,
        database.list_studies(patient_id),
        database.list_observations(patient_id),
        database.list_care_plans(patient_id),
        database.list_clinical_scores(patient_id),
        database.list_visit_notes(patient_id),
    )


def _remember_export(patient_id: str, kind: str, path: str) -> None:
    """Write down that a file was exported, with its hash.

    The file is on the disk of the machine; the report table is the
    audit trail of what left the record store and when.
    """
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    get_database().add_report(
        {
            "patient_id": patient_id,
            "kind": kind,
            "path": str(path),
            "sha256": digest,
        }
    )


@app.post("/patients/{patient_id}/export/csv")
async def export_patient_csv(patient_id: str, http_request: Request):
    """Every measurement of the patient as a CSV file.

    The verb is POST because the request has an effect: it writes a
    file and it adds a row to the audit trail. A GET that writes is
    something a page in the user's browser can ask for by itself - by
    loading an image whose source is the address of the export - and
    the sidecar would carry it out.

    The file leaves the encryption of the record, so the export asks
    for the operator.
    """
    require_operator(http_request)

    from plugins.patient_export import observations_csv

    _, _, observations, _, _, _ = _patient_records(patient_id)
    path = _export_directory() / _export_name(patient_id, "csv")
    path.write_text(observations_csv(observations), encoding="utf-8-sig")
    _remember_export(patient_id, "csv", str(path))
    return FileResponse(
        str(path),
        media_type="text/csv; charset=utf-8",
        filename=path.name,
    )


@app.post("/patients/{patient_id}/export/pdf")
async def export_patient_pdf_endpoint(patient_id: str, http_request: Request):
    """The longitudinal record of the patient as one PDF.

    A POST, because the request writes a file and an audit row.  The
    file leaves the encryption of the record, so the export asks for
    the operator.
    """
    require_operator(http_request)

    from plugins.patient_export import export_patient_pdf

    patient, studies, observations, care_plans, scores, notes = _patient_records(
        patient_id
    )
    path = _export_directory() / _export_name(patient_id, "pdf")
    export_patient_pdf(
        patient, studies, observations, care_plans, scores, str(path), notes
    )
    _remember_export(patient_id, "longitudinal-pdf", str(path))
    return FileResponse(
        str(path), media_type="application/pdf", filename=path.name
    )


@app.post("/patients/{patient_id}/export/zip")
async def export_patient_zip_endpoint(patient_id: str, http_request: Request):
    """The whole record as one ZIP: PDF, CSVs, JSON, FHIR and per-study reports.

    A POST, because the request writes a file and an audit row.  The
    file leaves the encryption of the record, so the export asks for
    the operator.
    """
    require_operator(http_request)

    from plugins.patient_export import export_patient_zip

    patient, studies, observations, care_plans, scores, notes = _patient_records(
        patient_id
    )
    path = _export_directory() / _export_name(patient_id, "zip")
    export_patient_zip(
        patient, studies, observations, care_plans, scores, str(path), notes
    )
    _remember_export(patient_id, "zip", str(path))
    return FileResponse(
        str(path), media_type="application/zip", filename=path.name
    )


@app.post("/studies")
async def save_study(request: StudyRequest, http_request: Request):
    """Write one examination into the record."""
    require_operator(http_request)
    try:
        return {"study": get_database().add_study(request.model_dump())}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/observations")
async def save_observations(
    observations: List[ObservationRequest], http_request: Request
):
    """Write measurements into the record."""
    require_operator(http_request)
    try:
        count = get_database().add_observations(
            [observation.model_dump() for observation in observations]
        )
        return {"written": count}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/reports")
async def save_report(request: ReportRequest, http_request: Request):
    """Write down that a report was exported."""
    require_operator(http_request)
    try:
        return {"report": get_database().add_report(request.model_dump())}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/audit")
async def audit_trail(limit: int = 100):
    """What was written into the record, newest first."""
    return {"entries": get_database().list_audit(limit)}


# Federated learning is deliberately not part of Stethos.
#
# There was a ``plugins/federated.py`` in this repository that spoke to a
# Flower server, and an endpoint that called it "available". Nothing
# imported it, it needed a torch runtime the sidecar does not have, and
# training across machines is the one thing this product promises not to
# do: the record of a patient never leaves the machine it is on. The
# module is gone and the endpoint now says what is true.
@app.get("/federated/info")
async def federated_info():
    return {
        "available": False,
        "reason": (
            "Stethos is local-only by design: no data and no gradient leaves "
            "the machine. Federated learning needs a server, and there is none."
        ),
    }


# Live breath-sound capture. The front end records the microphone
# through an AudioWorklet, cuts it into windows and sends every window to
# /inference as inline samples; the breath plugin classifies it with the
# shipped model. The window size here is the one the front end uses.
@app.get("/streaming/status")
async def streaming_status():
    breath = registry.get("breath")
    return {
        "available": breath is not None,
        "modality": "breath",
        "config": {
            "sample_rate": 16000,
            "window_duration": 2.0,
            "hop_duration": 1.0,
            "n_mels": 64,
        },
        "model": getattr(breath, "model_key", None) if breath is not None else None,
        "note": (
            "the samples travel over the loopback; nothing leaves the machine"
        ),
    }


def _serve_port() -> int:
    """The port the sidecar listens on.

    8765 is the port the app and the sidecar agree on. It can be moved
    with ``--port`` or with ``STETHOS_PORT``, which the smoke test needs:
    a machine that already runs something on 8765 would otherwise make
    the test fail for a reason that has nothing to do with the build.
    """
    for argument in sys.argv[1:]:
        if argument.startswith("--port="):
            return int(argument.split("=", 1)[1])
        if argument == "--port" and sys.argv.index(argument) + 1 < len(sys.argv):
            return int(sys.argv[sys.argv.index(argument) + 1])
    return int(os.environ.get("STETHOS_PORT", "8765"))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=_serve_port(), log_level="info")