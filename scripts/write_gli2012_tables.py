#!/usr/bin/env python3
"""Write the GLI-2012 look-up tables into the data file of the app.

The tables are the published ones of the Global Lung Function
Initiative (Quanjer et al., Eur Respir J 2012;40:1324-43). They are
taken from the ``rspiro`` package of Theodore Lytras, whose look-up
table was checked against an independent Python transcription
(``pyspiro``): for FEV1, FVC and FEV1/FVC the two agree at every knot
to within 5e-5, which is the rounding of the published tables
themselves.

    python scripts/write_gli2012_tables.py

The output is ``python/clinical/data/gli2012.csv``. The file is written
once and committed; the script is kept so that the file can be
regenerated and checked.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "python" / "clinical" / "data" / "gli2012.csv"

#: The parameters of the table. FEF25-75 is not among them: the two
#: independent transcriptions of that table do not agree for males
#: (they differ by up to 3.5e-2 at the knots, far more than the
#: rounding of the published tables), and a reference value that
#: cannot be corroborated is worse than no reference value.
PARAMETERS = ["FEV1", "FVC", "FEV1FVC"]

SEXES = {1: "male", 2: "female"}

HEADER = [
    "parameter",
    "sex",
    "agebound",
    "a0", "a1", "a2", "a3", "a4", "a5", "a6",
    "p0", "p1", "p2", "p3", "p4", "p5",
    "q0", "q1",
    "m0", "m1", "s0", "s1", "l0", "l1",
]


def load_lookup() -> "object":
    """The look-up table of the ``rspiro`` package."""
    try:
        import rdata
    except ImportError as exc:  # pragma: no cover - a build-time need
        raise SystemExit(
            "the rdata package is needed to regenerate the table: "
            "pip install rdata"
        ) from exc

    source = Path("/tmp/opencode/rspiro/R/sysdata.rda")
    if not source.exists():
        raise SystemExit(
            f"{source} not found; clone "
            f"https://github.com/thlytras/rspiro into /tmp/opencode first"
        )
    parsed = rdata.parser.parse_file(str(source))
    return rdata.conversion.convert(parsed)["lookup"]


def main() -> int:
    lookup = load_lookup()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for parameter in PARAMETERS:
        for sex, sex_name in SEXES.items():
            block = lookup[(lookup["f"] == parameter) & (lookup["gender"] == sex)]
            block = block.sort_values("agebound")
            if block.empty:
                raise SystemExit(f"no rows for {parameter} sex {sex}")
            for _, row in block.iterrows():
                rows.append(
                    {
                        "parameter": parameter,
                        "sex": sex_name,
                        "agebound": f"{float(row['agebound']):.2f}",
                        **{
                            name: f"{float(row[name]):.6f}"
                            for name in HEADER[3:]
                        },
                    }
                )

    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)

    size = OUTPUT.stat().st_size
    print(f"wrote {len(rows)} rows to {OUTPUT} ({size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
