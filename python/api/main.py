"""stethos sidecar
Local-only inference API for the stethos desktop shell.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
import sys
import torch
import uvicorn
import logging
from pathlib import Path
import tempfile
import shutil
import json

# Import plugins
from plugins.base import registry, InferenceInput, InferenceOutput, FusionInput, FusionOutput
from plugins.base.model_manager import ModelManager
from plugins.breath import register_breath_plugin
from plugins.cxr import register_cxr_plugin
from plugins.spirometry import register_spirometry_plugin
from plugins.fusion import register_fusion_plugin
from plugins.trajectory import create_longitudinal_plugin
from plugins.radiomics import create_3d_cxr_plugin
from plugins.fhir_export import export_fhir_from_stethos
from plugins.uncertainty import create_breath_uq, create_cxr_uq, create_spirometry_uq
from plugins.ct_emphysema.plugin import register_ct_emphysema_plugin
from plugins.sleep_staging.plugin import register_sleep_staging_plugin
from plugins.ct_quant.plugin import register_ct_quant_plugin
from plugins.adherence.plugin import register_adherence_plugin
from plugins.prognostication.plugin import register_prognostication_plugin
from plugins.classical_cv.plugin import register_classical_cv_plugin

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Stethos Sidecar API",
    version="0.1.0",
    description="Local multimodal respiratory ML API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:1420", "http://localhost:8765", "tauri://localhost"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Device setup — accelerator first (cuda, then apple silicon mps), cpu as the
# floor. Plugins receive this device and move their weights onto it. A device
# request can pin this down to a specific accelerator ("cuda" | "mps") or to
# "cpu"; "auto" (or unset) takes the best available.
DEVICE_OVERRIDE: Optional[str] = None


def _pick_device(override: Optional[str] = None) -> torch.device:
    if override == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if override == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
    if override == "cpu":
        return torch.device("cpu")
    # auto: best available accelerator, cpu as the floor
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = _pick_device(DEVICE_OVERRIDE)
logger.info(f"Using device: {DEVICE}")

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

# Register all plugins
register_breath_plugin(str(MODEL_DIR / "breath_cnn.pt") if (MODEL_DIR / "breath_cnn.pt").exists() else None)
register_cxr_plugin(
    str(MODEL_DIR / "cxr_classifier.pt") if (MODEL_DIR / "cxr_classifier.pt").exists() else None,
    str(MODEL_DIR / "cxr_segmenter.pt") if (MODEL_DIR / "cxr_segmenter.pt").exists() else None
)
register_spirometry_plugin(str(MODEL_DIR / "spirometry.pt") if (MODEL_DIR / "spirometry.pt").exists() else None)
register_fusion_plugin(str(MODEL_DIR / "fusion.pt") if (MODEL_DIR / "fusion.pt").exists() else None)

# Register new plugins
longitudinal_plugin = create_longitudinal_plugin(str(MODEL_DIR / "spirometry_trajectory.pt") if (MODEL_DIR / "spirometry_trajectory.pt").exists() else None)
cxr_3d_plugin = create_3d_cxr_plugin(str(MODEL_DIR / "cxr_3d_segmenter.pt") if (MODEL_DIR / "cxr_3d_segmenter.pt").exists() else None)

# Lazy ONNX model manager: models load on first use and the GPU stays inside
# a 10 GB budget (see plugins/base/model_manager.py).
MODEL_MANAGER = ModelManager(MODEL_DIR, vram_budget_gb=10.0, idle_ttl_seconds=300.0)

# CT emphysema / sleep staging / CT quantitative analysis (ONNX) - registered
# only when the model file is installed.
if MODEL_MANAGER.registry.get("ct_emphysema_v1") is not None:
    register_ct_emphysema_plugin(model_key="ct_emphysema_v1", model_manager=MODEL_MANAGER)
else:
    logger.info("ct_emphysema_v1 not installed - plugin not registered")

if MODEL_MANAGER.registry.get("sleep_staging_v1") is not None:
    register_sleep_staging_plugin(model_key="sleep_staging_v1", model_manager=MODEL_MANAGER)
else:
    logger.info("sleep_staging_v1 not installed - plugin not registered")

if MODEL_MANAGER.registry.get("ct_quant_v1") is not None:
    register_ct_quant_plugin(model_key="ct_quant_v1", model_manager=MODEL_MANAGER)
else:
    logger.info("ct_quant_v1 not installed - plugin not registered")

if MODEL_MANAGER.registry.get("adherence_v1") is not None:
    register_adherence_plugin(
        model_key="adherence_v1",
        technique_model_key="adherence_technique_v1",
        model_manager=MODEL_MANAGER,
    )
else:
    logger.info("adherence_v1 not installed - plugin not registered")

if MODEL_MANAGER.registry.get("prognostication_v1") is not None:
    register_prognostication_plugin(
        model_key="prognostication_v1", model_manager=MODEL_MANAGER
    )
else:
    logger.info("prognostication_v1 not installed - plugin not registered")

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
    input_path: str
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

# Health check
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "device_override": DEVICE_OVERRIDE,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_total_mb": torch.cuda.get_device_properties(0).total_memory / (1024**2) if torch.cuda.is_available() else 0,
        "loaded_plugins": [name for name, loaded in registry._loaded.items() if loaded],
        "available_plugins": [p.name for p in registry.list_plugins()],
        "onnx_models_loaded": MODEL_MANAGER.loaded,
        "estimated_vram_mb": round(MODEL_MANAGER.estimated_vram_mb, 1),
        "vram_budget_mb": round(MODEL_MANAGER.vram_budget_bytes / (1024**2), 1),
    }


class DeviceRequest(BaseModel):
    # "auto" | "cuda" | "mps" | "cpu" — re-loads every plugin on the new device
    device: str


@app.post("/device")
async def set_device(request: DeviceRequest):
    global DEVICE_OVERRIDE, DEVICE
    if request.device not in ("auto", "cuda", "mps", "cpu"):
        raise HTTPException(status_code=400, detail=f"unknown device: {request.device}")
    target = _pick_device(request.device if request.device != "auto" else None)
    if str(target) == str(DEVICE) and request.device == DEVICE_OVERRIDE:
        return await health_check()
    logger.info(f"Switching device {DEVICE} -> {target} (requested: {request.device})")
    for name in list(registry._plugins):
        registry.unload(name)
    DEVICE_OVERRIDE = request.device
    DEVICE = target
    for name in list(registry._plugins):
        registry.load(name, DEVICE)
    return await health_check()

# List available models
@app.get("/models")
async def list_models():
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
                "loaded": registry.is_loaded(p.name)
            }
            for p in registry.list_plugins()
        ],
        "onnx_models": MODEL_MANAGER.status(),
    }

# Single modality inference
@app.post("/inference", response_model=Dict[str, Any])
async def run_inference(request: InferenceRequest):
    plugin = registry.get(request.modality)
    if not plugin:
        raise HTTPException(status_code=404, detail=f"Modality '{request.modality}' not found")

    if not registry.is_loaded(request.modality):
        success = registry.load(request.modality, DEVICE)
        if not success:
            raise HTTPException(status_code=503, detail=f"Failed to load {request.modality} model")

    input_data = InferenceInput(
        modality=request.modality,
        data_path=request.input_path,
        options=request.options,
        patient_id=request.patient_id,
        study_id=request.study_id,
    )
    output = plugin.run_inference(input_data)
    return output.dict()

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
            options=options_dict,
            patient_id=patient_id,
            study_id=study_id
        )
        output = plugin.run_inference(input_data)
        return output.dict()
    finally:
        Path(tmp_path).unlink(missing_ok=True)

# Fusion inference
@app.post("/fusion", response_model=Dict[str, Any])
async def run_fusion(request: FusionRequest):
    fusion_plugin = registry.get("fusion")
    if not fusion_plugin:
        raise HTTPException(status_code=404, detail="Fusion plugin not found")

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
    return output.dict()

# Export report
@app.post("/export")
async def export_report(request: ExportRequest):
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


# Longitudinal trajectory prediction
class TrajectoryRequest(BaseModel):
    patient_id: str
    historical_visits: List[Dict[str, float]]
    time_deltas: Optional[List[float]] = None
    forecast_horizon: int = 5


@app.post("/trajectory")
async def predict_trajectory(request: TrajectoryRequest):
    """Predict longitudinal spirometry trajectory."""
    try:
        prediction = longitudinal_plugin.predict_trajectory(
            request.historical_visits,
            request.time_deltas,
            request.forecast_horizon
        )
        return {
            "patient_id": request.patient_id,
            "predicted_visits": prediction.predicted_visits,
            "time_horizon": prediction.time_horizon,
            "confidence_intervals": prediction.confidence_intervals,
            "progression_risk": prediction.progression_risk,
            "gold_progression": prediction.gold_progression
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 3D CXR segmentation + radiomics
class CXR3DRequest(BaseModel):
    volume_path: str
    lesion_mask_path: Optional[str] = None
    spacing: Optional[List[float]] = None


@app.post("/cxr/3d")
async def cxr_3d_analysis(request: CXR3DRequest):
    """3D segmentation and radiomics extraction."""
    try:
        import numpy as np
        volume = np.load(request.volume_path) if request.volume_path.endswith('.npy') else np.array([])
        masks = cxr_3d_plugin.segment_volume(volume)

        result = {"masks": {k: v.tolist() for k, v in masks.items()}}

        if request.lesion_mask_path:
            lesion_mask = np.load(request.lesion_mask_path)
            spacing = tuple(request.spacing) if request.spacing else None
            radiomics = cxr_3d_plugin.extract_radiomics(volume, lesion_mask, spacing)
            result["radiomics"] = {
                "first_order": radiomics.first_order,
                "shape": radiomics.shape,
                "glcm": radiomics.glcm,
                "glrlm": radiomics.glrlm,
                "glszm": radiomics.glszm,
                "ngtdm": radiomics.ngtdm,
                "gldm": radiomics.gldm
            }

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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

    import torch
    logits_tensor = torch.tensor(request.logits, dtype=torch.float32)
    labels_tensor = torch.tensor(request.labels, dtype=torch.long)

    result = uq.calibrate(logits_tensor, labels_tensor)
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

    import torch
    logits_tensor = torch.tensor(request.logits, dtype=torch.float32)

    result = uq.predict_with_uncertainty(logits_tensor)
    return result


# FHIR + CDS Hooks export
class FHIRExportRequest(BaseModel):
    patient_id: str
    modality_results: Dict[str, Any]
    fusion_result: Optional[Dict[str, Any]] = None
    patient_context: Optional[Dict[str, Any]] = None
    output_path: Optional[str] = None


@app.post("/export/fhir")
async def export_fhir(request: FHIRExportRequest):
    """Export results as FHIR Bundle + CDS Hooks."""
    try:
        result = export_fhir_from_stethos(
            request.patient_id,
            request.modality_results,
            request.fusion_result,
            request.patient_context,
            request.output_path
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Federated learning client info
@app.get("/federated/info")
async def federated_info():
    return {
        "available": True,
        "framework": "Flower (flwr)",
        "modalities": ["breath", "cxr", "spirometry", "fusion"],
        "privacy": ["differential_privacy", "secure_aggregation"]
    }


# Streaming inference status
@app.get("/streaming/status")
async def streaming_status():
    return {
        "available": True,
        "modality": "breath",
        "config": {
            "sample_rate": 16000,
            "window_duration": 2.0,
            "hop_duration": 1.0,
            "n_mels": 64
        },
        "offline_support": True
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")