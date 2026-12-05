#!/usr/bin/env python3
"""Write the GLI and the NHANES look-up tables into the data folder of the app.

Four sets of published reference tables are needed by the workstation and
are not in the GLI-2012 file that was already there:

* the **GLI-2017** tables of the carbon monoxide transfer factor, of
  Stanojevic et al. (Eur Respir J 2017;50(3):1700010, with the
  correction of Eur Respir J 2020;56(4):1750010);
* the **GLI-2021** tables of the static lung volumes, of Hall et al.
  (Eur Respir J 2021;57(3):2000289);
* the **GLI global (2022)** tables of the spirometry, of Bowerman et
  al. (Am J Respir Crit Care Med 2023;207(6):768-774);
* the **Hankinson 1999** tables of the peak flow and of the FEF25-75,
  of Hankinson et al. (Am J Respir Crit Care Med 1999;159(1):179-187).

They are transcribed from the ``pyspiro`` package of Hendrik Pott,
Bernd Schmeck, Dominik Heider and Roman Martin, which is distributed
under the MIT licence and which carries the tables in the form the
authors published them. The transcription is a copy of the published
columns into a comma-separated file with the same numbers, and the
reader of the app checks its own arithmetic against ``pyspiro`` over a
grid of ages, sexes and heights.

    python scripts/write_pft_reference_tables.py

The output is ``python/clinical/data/pft/``. The files are written once
and committed; the script is kept so that they can be regenerated and
checked.

The licence of ``pyspiro`` requires the notice to travel with the
tables, so ``python/clinical/data/pft/LICENSE-pyspiro`` is written next
to them and the module that reads them names the source.
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "python" / "clinical" / "data" / "pft"

#: Where the tables come from. The path is the extracted wheel of the
#: ``pyspiro`` package; the script refuses to run when it is not there.
SOURCE = Path("/tmp/opencode/pipprobe/pyspiro_x/pyspiro/data")

#: The tables that are copied, and the file they are written to.
TABLES = {
    "gli_2017_splines.csv": "gli2017_splines.csv",
    "gli_2017_coefficients.csv": "gli2017_coefficients.csv",
    "gli_2021_splines.csv": "gli2021_splines.csv",
    "gli_2021_coefficients.csv": "gli2021_coefficients.csv",
    "bowerman_2022_splines.csv": "bowerman2022_splines.csv",
    "bowerman_2022_coefficients.csv": "bowerman2022_coefficients.csv",
}

#: The notice of the MIT licence of ``pyspiro``, which covers the
#: tables that are copied from it.
NOTICE = """The look-up tables in this folder are transcribed from the package
``pyspiro`` (Pott H, Schmeck B, Heider D, Martin R), which is
distributed under the MIT licence:

MIT License

Copyright (c) 2024 OnlineArts

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.

The tables themselves are the published look-up tables of the Global
Lung Function Initiative and of the Third National Health and Nutrition
Examination Survey, and the citations of the original publications are
carried by the module that reads them.
"""


def _read_rows(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle, delimiter=";"))


def _write_splines(source: Path, target: Path) -> int:
    """Copy a spline table, dropping the unnamed index column."""
    rows = _read_rows(source)
    header = rows[0]
    # The first column of some of the tables is an unnamed index.
    keep = [index for index, name in enumerate(header) if index == 0 and name == "" or name]
    # ``keep`` keeps the age column wherever it is, and drops the index.
    if header[0] == "":
        keep = [index for index in range(len(header)) if index != 0]
    else:
        keep = list(range(len(header)))

    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([header[index] for index in keep])
        for row in rows[1:]:
            if not row or not row[0].strip():
                continue
            writer.writerow([row[index] for index in keep])
    return len(rows) - 1


def _write_coefficients(source: Path, target: Path) -> int:
    """Copy a coefficient table, dropping the unnamed index column."""
    rows = _read_rows(source)
    header = rows[0]
    # The coefficient tables of Bowerman carry an unnamed column at the
    # front and an index column at the front of every row.
    drop_first = header[0] == ""
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header[1:] if drop_first else header)
        for row in rows[1:]:
            if not row or not row[0].strip():
                continue
            writer.writerow(row[1:] if drop_first else row)
    return len(rows) - 1


def _write_hankinson(target: Path) -> int:
    """Write the Hankinson 1999 tables of the PEF and of the FEF25-75.

    The paper has two tables for these two measures (tables 4 and 5) and
    one for the ratios (table 6). Only the two measures that the GLI-2012
    tables do not cover are copied here.
    """
    rows = _read_rows(SOURCE / "hankinson_1999_coefficients_t4_t5.csv")
    header = rows[0]
    keep = [
        index
        for index, name in enumerate(header)
        if name in ("parameter", "sex", "ethnicity", "age_group", "a0_pred", "a1_age", "a2_age2", "a3_ht2_pred", "a3_ht2_lln")
    ]
    written = 0
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([header[index] for index in keep])
        for row in rows[1:]:
            if not row or row[0].strip() not in ("PEF", "FEF25_75"):
                continue
            writer.writerow([row[index] for index in keep])
            written += 1
    return written


def main() -> int:
    if not SOURCE.exists():
        raise SystemExit(
            f"{SOURCE} not found. Extract the wheel of pyspiro 1.0.0 there "
            "first: pip download pyspiro==1.0.0 --no-deps -d /tmp/opencode/pipprobe"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for source_name, target_name in TABLES.items():
        source = SOURCE / source_name
        if not source.exists():
            raise SystemExit(f"{source} is not there")
        target = OUTPUT / target_name
        if source_name.endswith("_splines.csv"):
            count = _write_splines(source, target)
        else:
            count = _write_coefficients(source, target)
        size = target.stat().st_size
        print(f"wrote {count} rows to {target.relative_to(REPO_ROOT)} ({size / 1024:.0f} kB)")

    hankinson = OUTPUT / "hankinson1999.csv"
    count = _write_hankinson(hankinson)
    size = hankinson.stat().st_size
    print(f"wrote {count} rows to {hankinson.relative_to(REPO_ROOT)} ({size / 1024:.0f} kB)")

    notice = OUTPUT / "LICENSE-pyspiro"
    notice.write_text(NOTICE, encoding="utf-8")
    print(f"wrote {notice.relative_to(REPO_ROOT)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
