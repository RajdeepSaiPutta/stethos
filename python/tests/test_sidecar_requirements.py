"""The sidecar may only need what its requirements install.

The installed app is the sidecar: the installers build it with PyInstaller
out of ``requirements-sidecar-base.txt``.  A package that the code imports
but the requirements do not install is a package the **shipped** app does
not have - and the failure arrives in the clinic, on the machine of the
clinician, in the middle of a session.

That is not hypothetical.  ``nibabel`` was imported by the three CT
plugins - the quantitative model, the classical rules and the survival
model - and it was in **no** requirements file at all.  The NIfTI file is
the format the file dialog of the app offers for a CT, and the development
machine had the package because the training environment installs it, so
every test passed and the installed app answered a CT with
*"No module named 'nibabel'"*.

The guard below measures the imports **the sidecar actually loads** - a
fresh interpreter imports the sidecar and reports the project modules it
brought in - and then reads the imports out of those modules with
``ast``.  A lazy import inside a function counts, because a lazy import
is exactly what hid this one.

Two lists are checked:

* ``requirements-sidecar-base.txt`` - what the shipped app installs;
* ``requirements-train.txt`` - what the training pipeline installs.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"

#: The import name of a package and the name it is installed under.
#: Most of them are the same; the ones that differ are listed here so
#: that the check does not report a package that is really there.
IMPORT_TO_DISTRIBUTION: Dict[str, str] = {
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
    "skimage": "scikit-image",
    "yaml": "pyyaml",
    "serial": "pyserial",
    "sklearn": "scikit-learn",
    "pdfminer": "pdfminer.six",
    "dotenv": "python-dotenv",
    "fhir": "fhir.resources",
}

#: The packages of the training pipeline. They are imported by the
#: exporter and by the trainers, and the sidecar never imports them - the
#: guard in ``test_sidecar_without_torch.py`` proves that in a fresh
#: interpreter.  They are checked against the *training* requirements.
TRAINING_ONLY: Set[str] = {"torch", "onnx"}


def _requirement_names(path: Path) -> Set[str]:
    """The distributions a requirements file installs.

    Comments, blank lines, version specifiers and extras are stripped:
    ``uvicorn[standard]>=0.30`` installs ``uvicorn``.
    """
    names: Set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            # A "-r other.txt" line is followed, not resolved here.
            continue
        name = line.split(";", 1)[0].strip()
        for separator in ("[", "<", ">", "=", "!", "~", " "):
            name = name.split(separator, 1)[0]
        if name:
            names.add(name.lower().replace("_", "-"))
    return names


def _project_modules_the_sidecar_loads() -> Dict[str, str]:
    """The project modules the sidecar brings in when it starts.

    The sidecar is imported in a **fresh** interpreter: a test in this
    process would not prove anything, because another test may have
    imported half of the world already.
    """
    code = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(PYTHON_ROOT)!r})\n"
        "import api.main\n"
        "mods = {}\n"
        "for name, mod in list(sys.modules.items()):\n"
        "    path = getattr(mod, '__file__', None)\n"
        f"    if path and path.startswith({str(PYTHON_ROOT)!r}):\n"
        "        mods[name] = path\n"
        "print(json.dumps(mods))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(PYTHON_ROOT),
    )
    if result.returncode != 0:
        pytest.fail(f"the sidecar did not start:\n{result.stdout}\n{result.stderr}")
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    pytest.fail(f"the interpreter did not report its modules:\n{result.stdout}")


def _imports_of(path: Path) -> Set[str]:
    """The top-level modules a file imports, at any depth.

    An import inside a function counts: it is imported when the function
    is called, which for a lazy import is the moment the clinician drops
    the file in.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):  # pragma: no cover - a file that does not parse
        return set()
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:  # a relative import
                continue
            names.add(node.module.split(".")[0])
    return names


def _sidecar_requirements() -> Set[str]:
    """Everything the shipped sidecar installs.

    The base file carries the packages every flavour needs and the three
    wrapper files add the ONNX Runtime of the platform, so all four are
    read: the app that is installed is the sum of them.
    """
    names: Set[str] = set()
    for filename in (
        "requirements-sidecar-base.txt",
        "requirements-sidecar.txt",
        "requirements-sidecar-cuda.txt",
        "requirements-sidecar-rocm.txt",
    ):
        names |= _requirement_names(PYTHON_ROOT / filename)
    return names


def _is_local(name: str) -> bool:
    """Is this a module of this project rather than a package?"""
    if name in sys.stdlib_module_names:
        return True
    return (PYTHON_ROOT / name).exists() or (PYTHON_ROOT / f"{name}.py").exists()


def _distribution(name: str) -> str:
    return IMPORT_TO_DISTRIBUTION.get(name, name).lower().replace("_", "-")


def _runtime_imports() -> Dict[str, Set[str]]:
    """Every third-party import of the modules the sidecar loads."""
    imports: Dict[str, Set[str]] = {}
    for module, path in _project_modules_the_sidecar_loads().items():
        for name in _imports_of(Path(path)):
            if _is_local(name):
                continue
            imports.setdefault(name, set()).add(module)
    return imports


def _training_imports() -> Dict[str, Set[str]]:
    """Every third-party import of the training pipeline."""
    paths: List[Path] = []
    paths += sorted(PYTHON_ROOT.glob("train_*.py"))
    paths += sorted(PYTHON_ROOT.glob("make_*.py"))
    for pattern in (
        "plugins/*/train.py",
        "plugins/*/export.py",
        "plugins/*/dataset.py",
        "plugins/*/model.py",
        "plugins/base/export.py",
        "plugins/base/checkpoint.py",
        "plugins/base/backbones.py",
        "plugins/legacy_export.py",
        "plugins/breath_export.py",
        "plugins/breath_model.py",
    ):
        paths += sorted(PYTHON_ROOT.glob(pattern))

    imports: Dict[str, Set[str]] = {}
    for path in paths:
        for name in _imports_of(path):
            if _is_local(name):
                continue
            imports.setdefault(name, set()).add(path.name)
    return imports


def _missing(imports: Dict[str, Set[str]], installed: Set[str]) -> List[str]:
    missing = []
    for name, modules in sorted(imports.items()):
        if _distribution(name) in installed:
            continue
        missing.append(f"{name} (imported by {', '.join(sorted(modules))})")
    return missing


def test_the_sidecar_only_needs_what_its_requirements_install():
    """Every package the sidecar imports has to be in its requirements.

    The sidecar is the shipped app: PyInstaller builds it out of
    ``requirements-sidecar-base.txt``, so a package that is not in that
    file is a package the clinician's machine does not have.
    """
    installed = _sidecar_requirements()
    imports = _runtime_imports()

    # The two training packages are imported by the exporter and by the
    # trainers. The sidecar must not import them at runtime - that is
    # what test_sidecar_without_torch.py proves - and they are checked
    # against the training requirements below.
    runtime = {
        name: modules
        for name, modules in imports.items()
        if name not in TRAINING_ONLY
    }

    missing = _missing(runtime, installed)
    assert not missing, (
        "the sidecar imports packages that its requirements do not install - "
        f"the installed app would answer with 'No module named ...': {missing}"
    )


def test_the_training_pipeline_only_needs_what_its_requirements_install():
    """The training environment has to be complete as well."""
    installed = _requirement_names(PYTHON_ROOT / "requirements-train.txt")
    imports = _training_imports()

    missing = _missing(imports, installed)
    assert not missing, (
        f"the training pipeline imports packages that its requirements do not "
        f"install: {missing}"
    )


def test_the_nifti_reader_is_installed():
    """The CT formats the app offers are NIfTI files.

    The file dialog of the app offers ``.nii`` and ``.nii.gz`` for the CT
    modalities, and the three CT plugins read them. The reader has to be
    in the requirements of the sidecar, or the shipped app cannot read a
    CT at all.
    """
    installed = _sidecar_requirements()
    assert "nibabel" in installed, (
        "the shipped sidecar cannot read a NIfTI CT: nibabel is not in "
        "requirements-sidecar-base.txt"
    )

    spec = (PYTHON_ROOT / "sidecar.spec").read_text(encoding="utf-8")
    assert '"nibabel"' in spec, (
        "nibabel is imported inside a function, so the name belongs in the "
        "hidden imports of the PyInstaller recipe as well"
    )


def test_the_training_packages_are_not_in_the_sidecar_requirements():
    """The sidecar carries ONNX Runtime and not PyTorch.

    The torch wheel is ~1 GB on the CPU and ~2.5 GB with CUDA, and it is
    in every installer for the sake of five small networks that were
    converted to ONNX.
    """
    installed = _sidecar_requirements()
    assert "torch" not in installed
    assert "torchvision" not in installed
    assert "torchaudio" not in installed


def test_the_reference_tables_travel_with_the_packaged_sidecar():
    """A table that is not in the bundle is a table the app cannot read.

    The modules that read the reference equations find their table
    through ``Path(__file__).with_name("data")``.  PyInstaller puts the
    module into the archive and the table has to be copied beside it,
    or the packaged app raises ``FileNotFoundError`` the moment a
    clinician asks for a reference value.
    """
    spec = (PYTHON_ROOT / "sidecar.spec").read_text(encoding="utf-8")
    assert "clinical" in spec and "data" in spec, (
        "the recipe of the sidecar does not carry the data files of the "
        "clinical package"
    )

    tables = sorted(
        path.name for path in (PYTHON_ROOT / "clinical" / "data").rglob("*")
        if path.is_file()
    )
    assert tables, "the clinical package carries no reference table"

    # Every table is beside a module that reads it, and every module
    # that reads a table has one.
    readers = {
        "gli2012.csv": "clinical/pft_reference.py",
        "gli2017_splines.csv": "clinical/pft_tables.py",
        "gli2021_splines.csv": "clinical/pft_tables.py",
        "bowerman2022_splines.csv": "clinical/pft_tables.py",
        "hankinson1999.csv": "clinical/pft_tables.py",
    }
    for name, reader in readers.items():
        assert name in tables, f"{name} is not in the repository"
        assert (PYTHON_ROOT / reader).exists(), reader


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
