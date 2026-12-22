#!/usr/bin/env python3
"""Package ``test-data/`` into the single zip attached to every release.

    python3 scripts/package-test-data.py [--output dist/stethos-test-data.zip]
                                         [--source test-data]

The one-command installers (``install.sh`` / ``install.ps1``) download this
asset from the latest GitHub release and unpack it into the user's Downloads
folder as ``stethos-test-data/``. The archive carries a top-level
``test-data/`` folder, so it can also be unzipped by hand anywhere.

Only files tracked in the tree are packed on purpose: the folder is the
demo/test corpus of the repository, and a stray local file in it must not
silently become part of a release users download.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_SUFFIXES = {".pyc", ".DS_Store"}
SKIP_PARTS = {"__pycache__"}


def tracked_files(source: Path) -> list[Path]:
    """Files under ``source`` known to git, falling back to the whole tree
    when this is not a checkout (e.g. a source tarball)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--", str(source.relative_to(ROOT))],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        out = None
    if out is not None and out.returncode == 0 and out.stdout.strip():
        return [ROOT / line.strip() for line in out.stdout.splitlines() if line.strip()]
    return sorted(p for p in source.rglob("*") if p.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="dist/stethos-test-data.zip",
                        help="zip file to write (default: dist/stethos-test-data.zip)")
    parser.add_argument("--source", default="test-data",
                        help="folder to package (default: test-data)")
    args = parser.parse_args()

    source = (ROOT / args.source).resolve()
    if not source.is_dir():
        print(f"no such folder: {source}", file=sys.stderr)
        return 1
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    files = [
        p for p in tracked_files(source)
        if p.is_file()
        and p.suffix not in SKIP_SUFFIXES
        and not (SKIP_PARTS & set(p.relative_to(source).parts))
    ]
    if not files:
        print(f"nothing to package under {source}", file=sys.stderr)
        return 1

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in files:
            arcname = f"test-data/{path.relative_to(source).as_posix()}"
            zf.write(path, arcname)

    sums = output.with_name("SHA256SUMS-test-data.txt")
    sums.write_text(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.name}\n")
    size = output.stat().st_size
    print(f"{output.name}: {size / 1e6:.1f} MB, {len(files)} files -> "
          f"{output.relative_to(ROOT) if output.is_relative_to(ROOT) else output}")
    print(f"{sums.name}: checksum of the zip above")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
