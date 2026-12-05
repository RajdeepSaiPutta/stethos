"""What a package carries, and what it may not carry.

The licence of the training data of a model travels into the package
that ships the weights.  A weight trained on a corpus that may not be
redistributed therefore may not be in a commercial installer at all: a
panel that is refused at run time but whose weights sit in the package
is a licence breach waiting to be found.

This module does the staging of the weights for the PyInstaller recipe,
so that the decision is in one place and can be tested.  The recipe
calls :func:`stage_models` and copies what it returns.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Tuple

__all__ = ["stage_models", "weight_files_for_distribution"]


def weight_files_for_distribution(models_dir: Path, distribution: str) -> Dict[str, List[str]]:
    """The weight files of a distribution, split into kept and left out.

    The metadata sidecar of a weight travels with it.  A model that may
    not be shipped leaves its sidecar behind as well, because a JSON
    file that describes weights that are not in the package is a
    question that the package cannot answer.
    """
    from clinical.provenance import blocked_weight_files, weights_for_distribution

    allowed = set(weights_for_distribution(distribution))
    blocked = set(blocked_weight_files(distribution))

    kept: List[str] = []
    left_out: List[str] = []
    for path in sorted(models_dir.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        if name in allowed:
            kept.append(name)
            continue
        # The sidecar of a weight that is left out goes with it.
        if path.suffix == ".json" and path.stem + ".onnx" in blocked:
            left_out.append(name)
            continue
        if name in blocked:
            left_out.append(name)
    return {"kept": kept, "left_out": left_out}


def stage_models(
    models_dir: Path,
    distribution: str,
    staging: Path,
) -> Tuple[List[str], List[str]]:
    """Copy the weights a distribution may ship into the staging folder.

    The two lists that come back are the files that were copied and the
    files that were left out.  The recipe prints the second one, because
    a package that leaves a weight out has to say so in the build log.
    """
    staging.mkdir(parents=True, exist_ok=True)
    split = weight_files_for_distribution(models_dir, distribution)
    for name in split["kept"]:
        shutil.copy2(models_dir / name, staging / name)
    return split["kept"], split["left_out"]
