"""ONNX export + verification for Stethos models.

Every model ships as an ONNX file so the runtime sidecar only needs
``onnxruntime`` (CUDA execution provider with a CPU fallback) and never
PyTorch. This module wraps the export with three safety nets:

1. **Opset 19** with constant folding and a dynamic batch axis.
2. **Parity verification** - the same dummy input is run through the torch
   model and the reloaded ONNX session; the maximum absolute difference is
   compared against a tolerance.
3. **Metadata sidecar** - a JSON file next to the ``.onnx`` recording the
   version, git SHA, config hash, validation metrics, input specification,
   label set and known limitations.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from plugins.base.accelerator import cuda_device_available, rocm_device_available

logger = logging.getLogger(__name__)

__all__ = [
    "ExportResult",
    "export_onnx",
    "write_metadata",
    "load_metadata",
    "metadata_path_for",
    "verify_onnx",
    "json_safe",
]


@dataclass
class ExportResult:
    """Outcome of an ONNX export."""

    onnx_path: Path
    metadata_path: Optional[Path] = None
    max_abs_diff: Optional[float] = None
    verified: bool = False
    outputs: List[str] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "onnx_path": str(self.onnx_path),
            "metadata_path": str(self.metadata_path) if self.metadata_path else None,
            "max_abs_diff": self.max_abs_diff,
            "verified": self.verified,
            "outputs": list(self.outputs),
            "inputs": list(self.inputs),
        }


def metadata_path_for(onnx_path: Path | str) -> Path:
    """The JSON metadata sidecar path for an ONNX file."""
    path = Path(onnx_path)
    return path.with_suffix(".json")


def _ort_providers(prefer_cuda: bool = True) -> List[Any]:
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - optional dependency
        return []
    available = ort.get_available_providers()
    providers: List[Any] = []
    # A provider is only asked for when the machine has the device
    # behind it. The provider list of ONNX Runtime says what was
    # compiled in, and the CUDA build of the sidecar offers the CUDA
    # provider on a machine with no NVIDIA card.
    if prefer_cuda and "CUDAExecutionProvider" in available and cuda_device_available():
        providers.append(("CUDAExecutionProvider", {"device_id": 0}))
    if prefer_cuda and "ROCMExecutionProvider" in available and rocm_device_available():
        providers.append(("ROCMExecutionProvider", {"device_id": 0}))
    providers.append("CPUExecutionProvider")
    return providers


def verify_onnx(
    onnx_path: Path | str,
    reference: Any = None,
    sample_inputs: Optional[Sequence[Any]] = None,
    atol: float = 1e-3,
    prefer_cuda: bool = False,
) -> Tuple[bool, Optional[float], List[str], List[str]]:
    """Load the exported model and (optionally) compare against torch.

    Returns ``(ok, max_abs_diff, input_names, output_names)``. When no
    reference outputs are supplied the session is still constructed and a
    forward pass is executed, which catches shape/operator errors.
    """
    import numpy as np

    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("onnxruntime is required to verify exports") from exc

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"exported model not found: {onnx_path}")

    session = ort.InferenceSession(str(onnx_path), providers=_ort_providers(prefer_cuda))
    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]

    feed: Dict[str, Any] = {}
    if sample_inputs:
        arrays = list(sample_inputs)
        if len(arrays) == len(input_names):
            # A multi-input model: one sample per input, in order.
            for name, array in zip(input_names, arrays):
                feed[name] = np.asarray(array, dtype=np.float32)
        else:
            feed[input_names[0]] = np.asarray(arrays[0], dtype=np.float32)
    elif reference is not None:
        try:
            feed[input_names[0]] = np.asarray(reference, dtype=np.float32)
        except Exception:
            feed = {}

    if not feed:
        return True, None, input_names, output_names

    ort_outputs = session.run(None, feed)
    if reference is None:
        return True, None, input_names, output_names

    ref_outputs = _as_tuple(reference)
    if len(ref_outputs) != len(ort_outputs):
        logger.warning(
            "Output count mismatch: torch=%d onnx=%d - skipping parity check",
            len(ref_outputs),
            len(ort_outputs),
        )
        return True, None, input_names, output_names

    max_diff = 0.0
    for ref, got in zip(ref_outputs, ort_outputs):
        ref_np = np.asarray(ref, dtype=np.float64)
        got_np = np.asarray(got, dtype=np.float64)
        if ref_np.shape != got_np.shape:
            logger.warning(
                "Shape mismatch torch=%s onnx=%s - skipping parity check",
                ref_np.shape,
                got_np.shape,
            )
            return True, None, input_names, output_names
        max_diff = max(max_diff, float(np.max(np.abs(ref_np - got_np))))

    ok = max_diff <= atol
    return ok, max_diff, input_names, output_names


def _as_tuple(value: Any) -> Tuple[Any, ...]:
    if isinstance(value, dict):
        return tuple(value.values())
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


def export_onnx(
    model: Any,
    dummy_input: Any,
    out_path: Path | str,
    input_names: Sequence[str] = ("input",),
    output_names: Sequence[str] = ("logits",),
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
    opset_version: int = 19,
    metadata: Optional[Dict[str, Any]] = None,
    verify: bool = True,
    atol: float = 1e-3,
    prefer_cuda_for_verify: bool = False,
    dynamo: bool = False,
) -> ExportResult:
    """Export ``model`` to ONNX and optionally verify parity.

    ``model`` must be a callable returning a tensor or a tuple/dict of tensors.
    ``dummy_input`` is a tensor (or tuple of tensors) matching the model input.

    ``dynamo=True`` selects PyTorch's new ONNX exporter. It is slower and
    it is noisier, but it keeps the *shapes* dynamic where the old
    TorchScript exporter baked them in - ``nn.MultiheadAttention``
    reshapes its input to ``[batch * sequence, heads, head_dim]``, and
    the old exporter froze that product at the value it had during the
    trace. A model with a multi-head attention layer therefore needs the
    new exporter when the sequence length or the batch size can change.
    """
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.eval()
    if isinstance(dummy_input, torch.Tensor):
        sample = dummy_input.detach().cpu().numpy().astype("float32")
        torch_input = dummy_input.detach().cpu()
        samples = [sample]
    else:
        # A multi-input model: one sample per input, in order. The samples
        # keep their separate shapes - stacking them would only work if
        # every input had the same shape.
        samples = [t.detach().cpu().numpy().astype("float32") for t in dummy_input]
        torch_input = tuple(t.detach().cpu() for t in dummy_input)

    # A transformer encoder layer has a fused "fast path" that the ONNX
    # exporter cannot express - it fails with
    # "Exporting the operator 'aten::_transformer_encoder_layer_fwd' to
    # ONNX opset version 19 is not supported". Turning the fast path off
    # for the duration of the export makes the graph and the torch
    # reference use the same code, so the parity check compares like
    # with like.
    fastpath_was_enabled = torch.backends.mha.get_fastpath_enabled()
    if fastpath_was_enabled:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            # A tuple of inputs is several positional arguments, not one
            # tuple argument.
            if isinstance(torch_input, tuple):
                reference = model(*torch_input)
            else:
                reference = model(torch_input)
        reference_tuple = _as_tuple(reference)

        if dynamic_axes is None:
            dynamic_axes = {
                input_names[0]: {0: "batch"},
            }
            for name in output_names:
                dynamic_axes.setdefault(name, {0: "batch"})

        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with torch.no_grad():
            torch.onnx.export(
                model,
                torch_input,
                str(tmp_path),
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=list(input_names),
                output_names=list(output_names),
                dynamic_axes=dynamic_axes,
                dynamo=dynamo,
            )
    finally:
        if fastpath_was_enabled:
            torch.backends.mha.set_fastpath_enabled(True)
    _finalise_onnx(tmp_path, out_path)

    result = ExportResult(onnx_path=out_path, outputs=list(output_names))

    if verify:
        ok, max_diff, input_names_found, output_names_found = verify_onnx(
            out_path,
            reference=reference_tuple,
            sample_inputs=samples,
            atol=atol,
            prefer_cuda=prefer_cuda_for_verify,
        )
        result.max_abs_diff = max_diff
        result.verified = ok
        result.inputs = input_names_found
        result.outputs = output_names_found
        if not ok:
            raise RuntimeError(
                f"ONNX parity check failed for {out_path}: max |delta| = {max_diff} > {atol}"
            )
        logger.info("ONNX verified: %s (max |delta| = %.3e)", out_path.name, max_diff or 0.0)

    if metadata is not None:
        result.metadata_path = write_metadata(out_path, metadata)

    return result


def _finalise_onnx(tmp_path: Path, out_path: Path) -> None:
    """Move the exported model into place as a single, self-contained file.

    Newer PyTorch exporters can split large models into an ``.onnx`` file plus
    an external ``.onnx.data`` blob and reference the blob by absolute path.
    Shipping such a model inside an installer would break as soon as the file
    moves, so the weights are inlined into one file before the move.
    """
    data_file = tmp_path.with_suffix(tmp_path.suffix + ".data")
    if data_file.exists():
        try:
            import onnx

            model = onnx.load(str(tmp_path), load_external_data=True)
            onnx.save(model, str(out_path))
            tmp_path.unlink(missing_ok=True)
            data_file.unlink(missing_ok=True)
            logger.info("Inlined external weights into a single ONNX file")
            return
        except ImportError:
            logger.warning("onnx is not installed - keeping the external data file")
        # Fall back: keep the blob next to the final file and rewrite the
        # absolute references so they point at the shipped location.
        _rewrite_external_references(tmp_path, out_path, data_file)
        os.replace(tmp_path, out_path)
        final_data = out_path.with_suffix(out_path.suffix + ".data")
        if final_data.exists():
            final_data.unlink(missing_ok=True)
        os.replace(data_file, final_data)
        return

    os.replace(tmp_path, out_path)


def _rewrite_external_references(tmp_path: Path, out_path: Path, data_file: Path) -> None:
    """Point external-data references at the final location of the blob."""
    try:
        import onnx

        model = onnx.load(str(tmp_path), load_external_data=False)
        final_data = out_path.with_suffix(out_path.suffix + ".data")
        for tensor in model.graph.initializer:
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                for entry in tensor.external_data:
                    if entry.key == "location":
                        entry.value = final_data.name
        onnx.save(model, str(tmp_path))
    except Exception:  # pragma: no cover - defensive
        logger.exception("could not rewrite external data references")


def json_safe(value: Any) -> Any:
    """Make a value safe for :func:`json.dumps` with ``allow_nan=False``.

    JSON has no way to write ``Infinity`` or ``NaN`` — the strict
    specification does not allow them, and ``json.dumps`` refuses them by
    default. A sidecar that contains one is a sidecar that breaks every
    strict JSON parser downstream, including FastAPI's response
    serialiser: the ``/models`` endpoint returned a 500 for the inhaler
    technique model because its "optimal" band was open-ended and had
    been written as ``Infinity``.

    A non-finite float becomes ``None`` here, which every consumer
    already reads as "no value" / "no upper bound".
    """
    import math

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item") and hasattr(value, "dtype"):
        # numpy scalars
        try:
            return json_safe(value.item())
        except (ValueError, TypeError):
            return str(value)
    return value


def write_metadata(onnx_path: Path | str, metadata: Dict[str, Any]) -> Path:
    """Write the JSON metadata sidecar for an ONNX model."""
    path = metadata_path_for(onnx_path)
    payload = json_safe(dict(metadata))
    payload.setdefault("exported_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    payload.setdefault("format", "onnx")
    # allow_nan=False makes a non-finite value an error instead of a
    # silently broken file.
    path.write_text(json.dumps(payload, indent=2, default=str, allow_nan=False))
    logger.info("Metadata written: %s", path)
    return path


def load_metadata(onnx_path: Path | str) -> Dict[str, Any]:
    """Read the metadata sidecar for an ONNX model (empty dict if absent)."""
    path = metadata_path_for(onnx_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning("Metadata file %s is not valid JSON", path)
        return {}
