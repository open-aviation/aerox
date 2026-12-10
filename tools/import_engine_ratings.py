#!/usr/bin/env python3
"""Copy the checked type-certificate thrust table into the tracked research table.

The input is the local archive table ``tcds_ratings_final.tsv`` (one row per
engine variant per document). The tool checks the column schema, the status
values and the numbers, and writes ``sources/engines/engine-ratings.tsv`` with
the rows in input order. Run from the repository root::

    uv run tools/import_engine_ratings.py
    uv run tools/import_engine_ratings.py --input path/to/table.tsv
"""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "sources/documents/thrust/tcds/tcds_ratings_final.tsv"
DEFAULT_OUTPUT = PROJECT_ROOT / "sources/engines/engine-ratings.tsv"
COLUMNS = [
    "engine_family",
    "variant",
    "takeoff_thrust_n",
    "takeoff_rating_type",
    "thrust_definition",
    "takeoff_flat_temp_c",
    "takeoff_time_limit_min",
    "apr_thrust_n",
    "mct_thrust_n",
    "mct_flat_temp_c",
    "authority",
    "doc_id",
    "doc_date",
    "page",
    "url",
    "status",
    "notes",
]
NUMERIC = [
    "takeoff_thrust_n",
    "takeoff_flat_temp_c",
    "takeoff_time_limit_min",
    "apr_thrust_n",
    "mct_thrust_n",
    "mct_flat_temp_c",
]
STATUS = {"verified", "conflict", "excluded"}
RATING_TYPES = {"normal", "apr", "bump"}
DEFINITIONS = {"net", "ideal", "unspecified"}


def load(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: columns differ from the schema {COLUMNS}")
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in reader]
    for number, row in enumerate(rows, start=2):
        where = f"{path.name}:{number} {row['variant']!r}"
        if not row["variant"] or not row["doc_id"] or not row["engine_family"]:
            raise ValueError(f"{where}: variant, engine_family and doc_id are required")
        if row["status"] not in STATUS:
            raise ValueError(f"{where}: status {row['status']!r} not in {STATUS}")
        if row["takeoff_rating_type"] not in RATING_TYPES:
            raise ValueError(f"{where}: unknown takeoff_rating_type")
        if row["thrust_definition"] not in DEFINITIONS:
            raise ValueError(f"{where}: unknown thrust_definition")
        for column in NUMERIC:
            if row[column] and not math.isfinite(float(row[column])):
                raise ValueError(f"{where}: {column} is not a finite number")
        if row["takeoff_thrust_n"] and row["mct_thrust_n"]:
            if float(row["mct_thrust_n"]) > float(row["takeoff_thrust_n"]) * 1.001:
                print(f"note: {where}: MCT exceeds the normal take-off thrust")
    return rows


def render(rows: list[dict[str, str]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(
        out, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    rendered = render(load(args.input))
    if args.check:
        current = args.output.exists() and args.output.read_text("utf-8") == rendered
        print(f"{args.output} is {'current' if current else 'stale'}")
        return 0 if current else 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"wrote {rendered.count(chr(10)) - 1} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
