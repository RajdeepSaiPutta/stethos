# Troubleshooting

Every answer here is about a problem that actually happens on a real
machine. The order is the order in which you should try the fixes.

---

## The app starts but the status bar says "sidecar unreachable"

The sidecar is a separate Python process that the app starts on launch. It
binds to `127.0.0.1:8765`.

**Check whether it is listening:**

```bash
curl -s http://127.0.0.1:8765/health | head -c 400
```

If that answers, the sidecar is fine and the problem is between the app and
the port — restart the app once, and check that nothing else is on 8765:

```bash
ss -ltnp | grep 8765
```

If the port is taken by another program, change it in
`src-tauri/src/python_manager.rs` (`PYTHON_PORT`) and in
`src-tauri/src/main.rs` (the three `http://127.0.0.1:8765` URLs).

**If the sidecar dies immediately**, run it by hand to see the error:

```bash
cd python
python -m uvicorn api.main:app --host 127.0.0.1 --port 8765
```

The usual causes, in order of frequency:

1. **A missing shared library.** On Linux, `ldd python/dist/stethos-sidecar
   | grep "not found"` shows them. The installer ships the runtime libraries
   in `python/dist/stethos-sidecar/_internal`.
2. **A wrong Python version.** The sidecar is built with Python 3.12 on the
   runners. A sidecar built with a different minor version will not import
   its own extensions.
3. **The GPU is in use.** The sidecar falls back to the CPU automatically;
   see *the GPU is not used* below.

---

## "the model is not registered"

The sidecar registers a plugin only when its model file is installed:

```
INFO:ct_quant_v2 not installed - plugin not registered
```

That is not a crash — it means `python/models/ct_quant_v2.onnx` is missing
from the installation. Check what the app sees:

```bash
curl -s http://127.0.0.1:8765/models | python3 -m json.tool | head -40
```

The `onnx_models` section lists every model the registry found, with its
metadata sidecar. If a model is missing from that list, the `.onnx` file was
not shipped — reinstall the package.

---

## The GPU is not used

The sidecar picks the device at startup and reports it in `/health`:

```bash
curl -s http://127.0.0.1:8765/health | python3 -c "import json,sys; print(json.load(sys.stdin)['device'])"
```

**On NVIDIA:** the CUDA build of ONNX Runtime must be the one that is
installed.

```bash
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

`CUDAExecutionProvider` has to be in that list. If it is not, the CPU
provider is used and the CT quantitative inference takes minutes instead of
seconds.

A provider in that list is not enough on its own: it says what was
**built in**, not what the machine can use. The sidecar asks the driver
how many devices it has and only asks ONNX Runtime for the CUDA provider
when there is one, so `/health` reports `"device": "cpu"` on a machine
with no NVIDIA card. To check the driver directly:

```bash
python3 -c "
import ctypes
d = ctypes.CDLL('libcuda.so.1')
d.cuInit(0)
n = ctypes.c_int(0)
d.cuDeviceGetCount(ctypes.byref(n))
print(n.value, 'CUDA device(s)')
"
```

`0` means the driver found no GPU: no card, a card the driver does not
support, or `CUDA_VISIBLE_DEVICES` hiding it.

The app also has a **cpu / gpu** switch in the header. It writes the choice
into the local profile and re-pins the sidecar after a restart.

**On AMD:** the provider is `ROCMExecutionProvider`. The ROCm build needs the
ROCm runtime libraries on the machine:

```bash
ldconfig -p | grep -E "libamdhip64|libMIOpen|libhipblas|libhipfft|librocm_smi64|libroctracer64"
```

The ROCm installer variant bundles them; a manual install needs the
`hip-runtime-amd`, `miopen-hip`, `hipblas`, `hipfft`, `rocm-smi-lib` and
`roctracer` packages of the same ROCm release. The AMD side of the probe
looks for `/dev/kfd`, the kernel interface of the `amdgpu` driver: if that
file is missing, the machine has no AMD GPU the provider can use.

**Both Linux packages carry the CPU runtime as well**, so the CPU path is
always there. The NVIDIA package uses the GPU when the machine has an
NVIDIA card and the CPU when it does not; the AMD package does the same
with ROCm. There is no separate CPU-only package to install.

**A common mistake:** the app shows `cuda` in the browser preview even when
there is no sidecar. That is a preview placeholder — it is only the real
`/health` answer that counts in the packaged app.

---

## Out of memory (CUDA / ROCm)

The sidecar keeps a hard budget: the model manager loads the ONNX models
lazily and evicts the least recently used ones when the budget
(10 GB by default) would be exceeded.

**If a single model does not fit**, it is the CT quantitative model — it runs
the whole CT volume through a sliding window. On a 12 GB card it fits; on a
4 GB card, run it on the CPU:

```bash
curl -s -X POST http://127.0.0.1:8765/device \
    -H 'Content-Type: application/json' -d '{"device": "cpu"}'
```

**If the GPU memory is reported as larger than the card**, another process
holds it:

```bash
nvidia-smi
```

---

## The CT quantitative model takes minutes

That is the expected behaviour on the CPU. The model runs over the whole
volume with a sliding window — a chest CT is roughly 300 slices at 1 mm
isotropic. On the GPU it takes seconds; on the CPU, one to seven minutes.

For a quick check, use the batch CLI on one volume:

```bash
python scripts/stethos_batch.py \
    --input-dir /data/one-ct --output-dir /tmp/ct-out --modality ct_quant
```

---

## The batch CLI finds no files

The CLI filters by extension, per modality. A `.nii.gz` file has the
extension `.gz`, and the CT modalities accept it — but the file must be
*below* the input directory:

```bash
python scripts/stethos_batch.py --input-dir /data/ct --output-dir /tmp/out \
    --modality ct_quant --pattern '*.nii.gz'
```

---

## The report export is empty

The report is built from the results of the **current session**. If the
patient was switched, the session of the previous patient was saved under
its own id and the report shows the new one.

The FHIR export only contains the modalities that actually succeeded — a
failed study is not silently written as "normal".

---

## The models were trained on synthetic data

Five of the shipped models were: breath sounds, chest X-ray, spirometry and
their fusion. Their cards in [`MODEL_CARDS.md`](../MODEL_CARDS.md) say so,
and their predictions must not be reported.

The five clinical workstations are trained on public cohorts and are
validated on held-out patients. Their measured performance is in the same
file.

---

## The app will not start after an update

The sidecar binary is versioned with the app. A stale sidecar in
`src-tauri/binaries/` next to a new frontend is the usual cause:

```bash
rm -f src-tauri/binaries/stethos-sidecar*
cd python && pyinstaller --clean -y sidecar.spec
cp dist/stethos-sidecar ../src-tauri/binaries/
```

---

## Still stuck

Collect these three things before opening an issue — they answer most of the
questions:

```bash
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/models
python3 -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"
```
