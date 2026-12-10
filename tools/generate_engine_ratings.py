#!/usr/bin/env python3
"""Generate the packaged engine rating table from the type-certificate research table.

The input ``sources/engines/engine-ratings.tsv`` has one row per engine variant
per document. The output ``src/aerox/data/engines/engine_ratings.csv`` has one
row per variant, selected with these rules:

- Only ``verified`` rows with a take-off thrust are used. A ``conflict`` row is
  used for its take-off thrust only; its maximum continuous thrust is left
  blank, so the model uses the default ratio.
- When two documents give the same variant, the newer ``doc_date`` is used.
- When one document prints two configurations of a variant, the first row in
  the research table is used.

Every ``doc_id`` must be a ``document_number`` in the source ledger.
Run from the repository root::

    uv run tools/generate_engine_ratings.py
    uv run tools/generate_engine_ratings.py --check
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "sources/engines/engine-ratings.tsv"
DEFAULT_OUTPUT = PROJECT_ROOT / "src/aerox/data/engines/engine_ratings.csv"
SOURCE_LEDGER = PROJECT_ROOT / "sources/sources.yml"
COLUMNS = [
    "engine",
    "engine_family",
    "takeoff_thrust_n",
    "takeoff_rating_type",
    "thrust_definition",
    "takeoff_flat_temp_c",
    "apr_thrust_n",
    "mct_thrust_n",
    "mct_flat_temp_c",
    "doc_id",
    "page",
    "note",
]


def load(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def select(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    chosen: dict[str, dict[str, str]] = {}
    notes: dict[str, str] = {}
    for row in rows:
        usable = row["status"] in {"verified", "conflict"} and row["takeoff_thrust_n"]
        if not usable:
            continue
        name = row["variant"]
        if row["status"] == "conflict":
            row = {**row, "mct_thrust_n": "", "mct_flat_temp_c": ""}
            notes[name] = "conflicting maximum continuous values; default ratio used"
        old = chosen.get(name)
        if old is None:
            chosen[name] = row
        elif old["doc_id"] == row["doc_id"]:
            notes[name] = "first of two configurations printed in the document"
        else:
            if row["doc_date"] > old["doc_date"]:
                chosen[name] = row
            notes[name] = "newer of two documents"
    out = []
    for name, row in chosen.items():
        out.append(
            {
                "engine": name,
                "engine_family": row["engine_family"],
                **{c: row[c] for c in COLUMNS[2:-1]},
                "note": notes.get(name, ""),
            }
        )
    return sorted(out, key=lambda r: (r["engine_family"], r["engine"]))


def ledger_documents() -> set[str]:
    ledger = yaml.safe_load(SOURCE_LEDGER.read_text(encoding="utf-8"))
    return {
        str(s["document_number"]) for s in ledger["sources"] if s.get("document_number")
    }


def render(rows: list[dict[str, str]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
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
    research = load(args.input)
    unknown = sorted({r["doc_id"] for r in research} - ledger_documents())
    if unknown:
        raise ValueError(f"documents missing from {SOURCE_LEDGER}: {unknown}")
    rows = select(research)
    rendered = render(rows)
    if args.check:
        if not args.output.exists() or args.output.read_text("utf-8") != rendered:
            print(f"stale generated engine rating table: {args.output}")
            return 1
        print(f"engine rating table is current: {len(rows)} variants")
        return 0
    args.output.write_text(rendered, encoding="utf-8")
    print(f"wrote {len(rows)} engine variants to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
