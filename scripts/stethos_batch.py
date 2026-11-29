"""stethos-batch — run one modality over a folder of studies, unattended.

    python scripts/stethos_batch.py \
        --input-dir  data/studies \
        --output-dir runs/batch/ct_quant \
        --modality   ct_quant

This is the batch half of the product: the same plugins the desktop app
calls, driven from the command line, so a clinic can process a night of
studies without a person in front of the screen.

What it writes into ``--output-dir``:

* ``<study>.json``   — the full result of every study
* ``summary.csv``    — one row per study with the headline numbers
* ``summary.json``   — the run summary (how many, how many failed, why)
* ``<study>.fhir.json`` — a FHIR bundle, with ``--format fhir``

Nothing leaves the machine: the plugins are the local ones, the models are
the local ONNX files and there is no network call anywhere in this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base import InferenceInput, registry  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("stethos_batch")


#: The file extensions each modality accepts, and the label used for it.
MODALITY_FILES: Dict[str, Dict[str, Any]] = {
    "breath": {"extensions": [".wav", ".mp3", ".flac"], "label": "Breath sounds"},
    "cxr": {"extensions": [".dcm", ".dicom", ".png", ".jpg", ".jpeg"], "label": "Chest X-ray"},
    "spirometry": {"extensions": [".json", ".csv"], "label": "Spirometry"},
    "ct_emphysema": {"extensions": [".dcm", ".dicom", ".nii", ".gz", ".npy", ".png", ".jpg", ".jpeg"], "label": "CT emphysema"},
    "ct_quant": {"extensions": [".nii", ".gz", ".npy"], "label": "CT quantification"},
    "sleep_staging": {"extensions": [".edf", ".csv", ".npy"], "label": "Sleep staging"},
    "adherence": {"extensions": [".wav", ".mp3", ".flac", ".npy"], "label": "Inhaler adherence"},
    "prognostication": {"extensions": [".nii", ".gz", ".npy", ".dcm", ".dicom", ".zip"], "label": "Survival prognosis"},
}


def pick_device(request: str):
    import torch

    if request == "cpu":
        return torch.device("cpu")
    if request == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("cuda was requested but no CUDA device is available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def register_plugins(model_dir: Path):
    """Register every plugin whose model file is installed."""
    from plugins.base.model_manager import ModelManager

    manager = ModelManager(model_dir, vram_budget_gb=10.0, idle_ttl_seconds=300.0)

    from plugins.breath import register_breath_plugin
    from plugins.cxr import register_cxr_plugin
    from plugins.spirometry import register_spirometry_plugin
    from plugins.fusion import register_fusion_plugin
    from plugins.ct_emphysema.plugin import register_ct_emphysema_plugin
    from plugins.ct_quant.plugin import register_ct_quant_plugin
    from plugins.sleep_staging.plugin import register_sleep_staging_plugin
    from plugins.adherence.plugin import register_adherence_plugin
    from plugins.prognostication.plugin import register_prognostication_plugin

    register_breath_plugin(str(model_dir / "breath_cnn.pt") if (model_dir / "breath_cnn.pt").exists() else None)
    register_cxr_plugin(
        str(model_dir / "cxr_classifier.pt") if (model_dir / "cxr_classifier.pt").exists() else None,
        str(model_dir / "cxr_segmenter.pt") if (model_dir / "cxr_segmenter.pt").exists() else None,
    )
    register_spirometry_plugin(str(model_dir / "spirometry.pt") if (model_dir / "spirometry.pt").exists() else None)
    register_fusion_plugin(str(model_dir / "fusion.pt") if (model_dir / "fusion.pt").exists() else None)

    for key, register in (
        ("ct_emphysema_v1", register_ct_emphysema_plugin),
        ("ct_quant_v1", register_ct_quant_plugin),
        ("sleep_staging_v1", register_sleep_staging_plugin),
        ("adherence_v1", register_adherence_plugin),
        ("prognostication_v1", register_prognostication_plugin),
    ):
        if manager.registry.get(key) is not None:
            if key == "adherence_v1":
                register(
                    model_key="adherence_v1",
                    technique_model_key="adherence_technique_v1",
                    model_manager=manager,
                )
            else:
                register(model_key=key, model_manager=manager)
        else:
            logger.info("%s is not installed - the plugin is not registered", key)
    return manager


def find_studies(input_dir: Path, extensions: Iterable[str], pattern: str = "") -> List[Path]:
    """Every file below ``input_dir`` with one of the given extensions."""
    found: List[Path] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        if pattern and not path.match(pattern):
            continue
        name = path.name.lower()
        # ".nii.gz" counts as one extension, not two
        if any(name.endswith(extension) for extension in extensions):
            found.append(path)
    return found


#: The headline numbers of every modality, for the summary table.
SUMMARY_FIELDS: Dict[str, List[str]] = {
    "breath": ["prediction", "confidence"],
    "cxr": ["finding_count", "cardiothoracic_ratio"],
    "spirometry": ["pattern", "gold_stage", "fev1_fvc_ratio"],
    "ct_emphysema": ["pattern", "severity", "confidence"],
    "ct_quant": ["lung_volume_ml", "lav_percent", "gg_percent", "mean_hu"],
    "sleep_staging": ["stage", "sleep_efficiency_percent", "total_sleep_time_minutes"],
    "adherence": ["adherence_status", "doses_detected", "doses_taken", "mean_peak_flow_lpm"],
    "prognostication": ["risk_band", "risk_score", "one_year_survival"],
}


def headline(modality: str, results: Dict[str, Any]) -> Dict[str, Any]:
    """The numbers of one result that belong in the summary table."""
    row: Dict[str, Any] = {}
    if modality == "cxr":
        row["finding_count"] = len(results.get("positive_findings") or [])
        row["cardiothoracic_ratio"] = (results.get("measurements") or {}).get("cardiothoracic_ratio")
    elif modality == "sleep_staging":
        summary = results.get("summary") or {}
        row["sleep_efficiency_percent"] = summary.get("sleep_efficiency_percent")
        row["total_sleep_time_minutes"] = summary.get("total_sleep_time_minutes")
    elif modality == "prognostication":
        survival = results.get("survival_probability") or {}
        row["one_year_survival"] = survival.get("1_year")
    else:
        for field in SUMMARY_FIELDS.get(modality, []):
            row[field] = results.get(field)
    return row


def run_study(
    plugin: Any,
    modality: str,
    path: Path,
    options: Dict[str, Any],
    patient_id: str,
) -> Dict[str, Any]:
    """Run one study through the plugin and return the serialisable result."""
    started = time.time()
    try:
        output = plugin.run_inference(
            InferenceInput(
                modality=modality,
                data_path=str(path),
                options={**options, "patient_id": patient_id},
            )
        )
        payload = {
            "study": str(path),
            "study_name": path.name,
            "modality": modality,
            "success": bool(output.success),
            "error": output.error,
            "results": output.results or {},
            "metadata": output.metadata or {},
            "inference_time_ms": output.inference_time_ms,
            "seconds": round(time.time() - started, 2),
        }
    except Exception as exc:  # a broken study must not stop the batch
        logger.exception("%s failed", path.name)
        payload = {
            "study": str(path),
            "study_name": path.name,
            "modality": modality,
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "results": {},
            "metadata": {},
            "seconds": round(time.time() - started, 2),
        }
    return payload


def write_fhir(payload: Dict[str, Any], output_dir: Path, patient_id: str) -> Optional[Path]:
    """The FHIR bundle of one study."""
    if not payload.get("success"):
        return None
    from plugins.fhir_export import export_fhir_from_stethos

    try:
        exported = export_fhir_from_stethos(
            patient_id=patient_id,
            modality_results={payload["modality"]: payload},
            fusion_result=None,
            patient_context={"patient_id": patient_id},
        )
    except Exception:
        logger.exception("the FHIR export of %s failed", payload["study_name"])
        return None
    path = output_dir / f"{Path(payload['study_name']).stem}.fhir.json"
    path.write_text(json.dumps(exported, indent=2))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run one Stethos modality over a folder of studies"
    )
    parser.add_argument("--input-dir", required=True, help="the folder with the studies")
    parser.add_argument("--output-dir", required=True, help="where the results are written")
    parser.add_argument(
        "--modality",
        required=True,
        choices=sorted(MODALITY_FILES),
        help="the modality to run",
    )
    parser.add_argument(
        "--format",
        default="json",
        choices=["json", "fhir", "both"],
        help="json: one result file per study · fhir: a FHIR bundle per study",
    )
    parser.add_argument("--pattern", default="", help="only the files matching this glob")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many studies")
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"], help="where the model runs"
    )
    parser.add_argument(
        "--options",
        default="{}",
        help="the options of the plugin as JSON (e.g. '{\"age\": 70}')",
    )
    parser.add_argument(
        "--patient-id", default="batch", help="the patient id used in the FHIR bundles"
    )
    parser.add_argument(
        "--model-dir",
        default=str(REPO_ROOT / "python" / "models"),
        help="the folder with the model files",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.is_dir():
        logger.error("%s is not a directory", input_dir)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        options = json.loads(args.options)
    except json.JSONDecodeError as exc:
        logger.error("--options is not valid JSON: %s", exc)
        return 1

    extensions = MODALITY_FILES[args.modality]["extensions"]
    studies = find_studies(input_dir, extensions, args.pattern)
    if args.limit:
        studies = studies[: args.limit]
    if not studies:
        logger.error(
            "no %s files below %s (looked for %s)",
            args.modality,
            input_dir,
            ", ".join(extensions),
        )
        return 1

    device = pick_device(args.device)
    logger.info(
        "running %s on %d studies with %s (device: %s)",
        args.modality,
        len(studies),
        MODALITY_FILES[args.modality]["label"],
        device,
    )
    register_plugins(Path(args.model_dir))

    plugin = registry.get(args.modality)
    if plugin is None:
        logger.error(
            "the plugin %s is not registered - is its model installed?", args.modality
        )
        return 1
    if not registry.is_loaded(args.modality):
        if not registry.load(args.modality, device):
            logger.error("the model of %s could not be loaded", args.modality)
            return 1

    rows: List[Dict[str, Any]] = []
    payloads: List[Dict[str, Any]] = []
    for index, path in enumerate(studies, start=1):
        payload = run_study(plugin, args.modality, path, options, args.patient_id)
        payloads.append(payload)

        stem = Path(path.name).stem
        (output_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2))
        if args.format in ("fhir", "both"):
            write_fhir(payload, output_dir, args.patient_id)

        row = {
            "study": path.name,
            "success": payload["success"],
            "seconds": payload["seconds"],
            "error": payload.get("error") or "",
        }
        row.update(headline(args.modality, payload.get("results") or {}))
        rows.append(row)

        status = "ok" if payload["success"] else f"FAILED: {payload.get('error')}"
        logger.info("%d/%d %s — %s", index, len(studies), path.name, status)

    fields = ["study", "success", "seconds"] + SUMMARY_FIELDS.get(args.modality, []) + ["error"]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    failed = [row for row in rows if not row["success"]]
    summary = {
        "modality": args.modality,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "studies": len(rows),
        "succeeded": len(rows) - len(failed),
        "failed": len(failed),
        "device": str(device),
        "total_seconds": round(sum(row["seconds"] for row in rows), 1),
        "failures": [
            {"study": row["study"], "error": row["error"]} for row in failed
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "%d/%d studies succeeded in %.1f s — %s",
        summary["succeeded"],
        summary["studies"],
        summary["total_seconds"],
        output_dir,
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
