# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for the bundled Python sidecar.

Build (from the ``python/`` directory):

    pyinstaller --clean -y sidecar.spec

The output is a single self-contained executable at
``python/dist/stethos-sidecar`` (``.exe`` on Windows).

There is **no torch** in the bundle. Every shipped model runs through
ONNX Runtime, so the sidecar carries ONNX Runtime and not PyTorch. The
CUDA build pulls the CUDA 12 runtime and cuDNN 9 in through the
``cuda``/``cudnn`` extras of ``onnxruntime-gpu``; the recipe copies the
``nvidia`` directory into the bundle and a runtime hook loads those
libraries by their full path, so the ONNX Runtime CUDA provider finds
them (the dynamic loader does not search the bundle).
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

block_cipher = None

HERE = Path(SPECPATH).resolve()

hiddenimports = [
    "fastapi",
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "pydantic",
    "pydantic.v1",
    "pydantic_core",
    "pydantic_settings",
    "numpy",
    "scipy",
    "cv2",
    "PIL",
    "pydicom",
    "fhir.resources",
    "reportlab",
    "jinja2",
    "yaml",
    "dotenv",
    "pandas",
    "packaging",
    "python_multipart",
    # The encryption of the patient record at rest. The cipher is
    # imported inside a function, so the name is written here as well:
    # a missing entry would show up as a runtime error in the clinic
    # when the first record is written.
    "cryptography",
    "cryptography.hazmat.primitives.ciphers.aead",
    "onnxruntime",
    "onnxruntime.capi._pybind_state",
    "onnxruntime.capi.onnxruntime_pybind11_state",
    "tifffile",
    "pyedflib",
    # The NIfTI reader. The import sits inside a function, so the name
    # is written here as well: a missing entry would show up as a
    # runtime error in the clinic ("No module named 'nibabel'") when a
    # CT is dropped in, and not as a build failure.
    "nibabel",
    "nibabel.files",
    "nibabel.loadsave",
    # The serial port of a spirometer. The list_ports backend is
    # different on every platform, and PyInstaller's hook does not
    # always find it.
    "serial",
    "serial.tools",
    "serial.tools.list_ports",
    "serial.tools.list_ports_linux",
    "serial.tools.list_ports_windows",
    "serial.tools.list_ports_osx",
    "serial.urlhandler.protocol_socket",
]

# Only the ONNX graphs and their metadata sidecars are shipped. The
# PyTorch checkpoints the legacy models were converted from live in
# ``python/models_legacy`` and stay out of the installer - the sidecar
# does not need a torch runtime to run an ONNX graph.
#
# A **commercial** distribution does not ship the weights of the panels
# whose training data may not be redistributed.  The licence of the
# training data travels with the weights, so a weight file in the
# installer is a licence question in the package: the file is left out
# of the package, not only refused at run time.
#
# The list comes from the registry of the evidence, so there is one
# place that knows which panel may not be shipped.
DISTRIBUTION = os.environ.get("STETHOS_DISTRIBUTION", "research").strip().lower()
MODELS_SOURCE = HERE / "models"

if DISTRIBUTION == "commercial":
    sys.path.insert(0, str(HERE))
    from clinical.provenance import blocked_weight_files, weights_for_distribution

    _blocked = set(blocked_weight_files("commercial"))
    _allowed = set(weights_for_distribution("commercial"))
    _staging = Path(tempfile.mkdtemp(prefix="stethos-models-"))
    for _source in sorted(MODELS_SOURCE.iterdir()):
        if not _source.is_file():
            continue
        if _source.name in _blocked:
            print(f"[sidecar] the commercial build leaves out {_source.name}")
            continue
        # The metadata sidecar of a blocked model goes with it.
        if _source.suffix == ".json" and _source.stem + ".onnx" in _blocked:
            print(f"[sidecar] the commercial build leaves out {_source.name}")
            continue
        shutil.copy2(_source, _staging / _source.name)
    MODELS_SOURCE = _staging
    print(f"[sidecar] commercial distribution: {len(_allowed)} weight files")

datas = [(str(MODELS_SOURCE), "models")]

# The plugin package is bundled as bytecode by PyInstaller; the YAML
# configuration files are data and have to be copied explicitly.
datas += [
    (str(path), f"plugins/{path.parent.name}")
    for path in sorted((HERE / "plugins").rglob("*.yaml"))
]

# The reference tables of the lung function equations are data files
# that live next to the module that reads them, and the module finds
# them through ``Path(__file__).with_name("data")``.  PyInstaller puts
# the module in the archive and the table has to travel with it, or the
# packaged app cannot compute a single reference value.
datas += [
    (str(path), f"clinical/data/{path.parent.name}")
    for path in sorted((HERE / "clinical" / "data").rglob("*"))
    if path.is_file()
]

binaries = []

# The CUDA runtime libraries of the `nvidia-*-cu12` wheels live in the
# `nvidia` directory of site-packages, one subdirectory per package
# (`nvidia/cudnn/lib`, `nvidia/cublas/lib`, ...). The ONNX Runtime CUDA
# provider loads them by name, so they have to travel with the bundle.
#
# A package is taken from **one** directory only: cuDNN is split into
# several libraries, and a bundle that mixes two versions of them makes
# the provider fail with "cuDNN sublibrary version mismatch".
try:
    import site

    site_dirs = list(site.getsitepackages())
    if getattr(site, "ENABLE_USER_SITE", True):
        site_dirs.append(site.getusersitepackages())

    seen_packages = set()
    for site_dir in site_dirs:
        nvidia = Path(site_dir) / "nvidia"
        if not nvidia.is_dir():
            continue
        for package in sorted(nvidia.iterdir()):
            lib = package / "lib"
            if not lib.is_dir() or package.name in seen_packages:
                continue
            seen_packages.add(package.name)
            for so in sorted(lib.iterdir()):
                if so.is_symlink() or not so.is_file():
                    continue
                if ".so" not in so.name and ".dll" not in so.name:
                    continue
                binaries.append((str(so), str(Path("nvidia") / package.name / "lib")))
except Exception:  # pragma: no cover - build-time convenience only
    pass

# Ship the AMD runtime that onnxruntime-rocm links against. The libraries
# live under /opt/rocm-<version>/lib and have to travel with the sidecar so
# the installer works on a machine without a system-wide ROCm install.
# The check is on the directory, not on the torch flavour: the ROCm build of
# the sidecar may well use the CPU torch wheel (the ONNX models are what run
# on the GPU), but it still needs these shared objects.
try:
    import glob

    for rocm_root in sorted(glob.glob("/opt/rocm-*")):
        lib_dir = Path(rocm_root) / "lib"
        if not lib_dir.is_dir():
            continue
        for so in sorted(lib_dir.glob("*.so*")):
            if so.is_symlink() or not so.is_file():
                continue
            binaries.append((str(so), "rocm/lib"))
except Exception:  # pragma: no cover - build-time convenience only
    pass

# The ROCm execution provider is a separate shared object inside the
# onnxruntime package; PyInstaller's hook does not always pick it up.
try:
    import onnxruntime  # noqa: F401

    import onnxruntime.capi as _capi

    _capi_dir = Path(_capi.__file__).resolve().parent
    for _provider in _capi_dir.glob("libonnxruntime_providers_rocm.so*"):
        if _provider.is_symlink() or not _provider.is_file():
            continue
        binaries.append((str(_provider), "onnxruntime/capi"))
except Exception:  # pragma: no cover - CPU-only build
    pass

a = Analysis(
    [str(HERE / "api" / "main.py")],
    pathex=[str(HERE)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(HERE / "runtime_hooks" / "cuda_libs.py")],
    excludes=[
        "tkinter",
        "matplotlib",
        "notebook",
        "jupyter",
        "IPython",
        "pytest",
        "sphinx",
        "docutils",
        "tests",
        "SimpleITK",
        "monai",
        "albumentations",
        "librosa",
        "soundfile",
        "numba",
        "llvmlite",
        "torch",
        "torchvision",
        "torchaudio",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="stethos-sidecar",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
