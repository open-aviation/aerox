#!/usr/bin/env python3
"""Fit the drag-rise coefficient of ``aerox.models.drag.wave``.

The drag-rise term adds ``K max(M - M_on, 0)^3`` to the wave drag, with
``M_on = max(M_cruise, MMO - G)``, the record cruise Mach ``drag.reference_mach``
and the fixed margin ``G = DRAG_RISE_ONSET_MARGIN``. The script fits ``K`` to
the flight-test drag curves of ten transport types in Obert, Aerodynamic
Design of Transport Aircraft (2009), chapter 24, as digitized by Krull (2025,
doi:10.7910/DVN/2UBNIE). The digitized curves are read from the tracked
workbook ``sources/drag-polars-krull-2025/HyperbolicTangent.xlsx``.

For each fixed-lift curve, the target is the measured drag rise above the
record cruise Mach minus the rise of the model without the term:

    r(M) = [CD_meas(M) - CD_meas(M_cruise)] - [CD_model(M) - CD_model(M_cruise)]

on a 0.0025 Mach grid from the cruise Mach to MMO, or to the end of the curve
if it ends below MMO. The model uses the record reference Reynolds number per
metre scaled with the Mach number. ``K`` is the linear least-squares fit with
equal weight per type. The 747-100, A300B2 and A340-200 curves use the
geometry of the B744, A306 and A343 records.

The script prints ``K``, its range when one type is left out, and per type the
RMS error of the rise and the ratio of model to measured drag at MMO, without
and with the term in ``wave.py``. ``--check`` fails when
``DRAG_RISE_COEFFICIENT`` differs from the fit by more than ``TOLERANCE``.
Run from the repository root::

    uv run tools/fit_drag_rise_term.py
    uv run tools/fit_drag_rise_term.py --check
"""

from __future__ import annotations

import argparse
import re
import zipfile
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from aerox import load_aircraft
from aerox.models.drag import build_drag_model
from aerox.models.drag import wave as W

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = PROJECT_ROOT / "sources/drag-polars-krull-2025/HyperbolicTangent.xlsx"
# Obert type: (worksheet, type label in the first row, aerox record)
TYPES = {
    "737-300": ("24.72-B737-300", "B737-300", "B733"),
    "737-800": ("24.72-B737-800", "B737-800", "B738"),
    "747-100": ("24.78-B747", "B747-100", "B744"),
    "757-200": ("24.90-B757", "B757-200", "B752"),
    "767-300": ("24.96-B767", "B767-300", "B763"),
    "777-200": ("24.99-B777", "B777-200", "B772"),
    "A300B2": ("24.107-A300", "A300-B2", "A306"),
    "A320-200": ("24.123-A320B737", "A320-200", "A320"),
    "A340-200": ("24.131-A340", "A340-200", "A343"),
    "MD-11": ("24.26-MD", "MD-11", "MD11"),
}
EXPECTED_POINTS = 3933
EXPECTED_CURVES = 37
STEP = 0.0025
COUNT = 1e-4
# Absolute tolerance of --check. The constant in wave.py is the fit rounded to
# a whole number.
TOLERANCE = 1.0

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_CLEAN_LINE = re.compile(r"cl(\d+(?:\.\d+)?)")


def _column(reference: str) -> int:
    index = 0
    for char in re.match(r"[A-Z]+", reference).group():
        index = 26 * index + ord(char) - 64
    return index - 1


def _sheets(path: Path) -> dict[str, list[dict[int, object]]]:
    """Cell values of the worksheets, as rows of {column index: value}."""

    with zipfile.ZipFile(path) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", _NS):
                strings.append(
                    "".join(t.text or "" for t in item.iter(f"{{{_NS['m']}}}t"))
                )
        workbook = ElementTree.fromstring(book.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.get("Id"): rel.get("Target") for rel in rels}
        out = {}
        for sheet in workbook.find("m:sheets", _NS):
            target = targets[sheet.get(_REL)].lstrip("/")
            target = target if target.startswith("xl/") else "xl/" + target
            root = ElementTree.fromstring(book.read(target))
            rows = []
            for row in root.iter(f"{{{_NS['m']}}}row"):
                values = {}
                for cell in row.findall("m:c", _NS):
                    value = cell.find("m:v", _NS)
                    if value is None or value.text is None:
                        continue
                    kind = cell.get("t")
                    if kind in ("b", "e"):
                        continue
                    if kind == "s":
                        values[_column(cell.get("r"))] = strings[int(value.text)]
                    elif kind in ("str", "inlineStr"):
                        values[_column(cell.get("r"))] = value.text
                    else:
                        values[_column(cell.get("r"))] = float(value.text)
                rows.append(values)
            out[sheet.get("name")] = rows
    return out


def obert_curves(path: Path = WORKBOOK) -> dict[str, dict[float, np.ndarray]]:
    """Digitized Obert curves: {type: {CL: array of (Mach, CD)}}."""

    sheets = _sheets(path)
    labels = {label for _, label, _ in TYPES.values()}
    out: dict[str, dict[float, np.ndarray]] = {}
    for name, (sheet, label, _) in TYPES.items():
        rows = sheets[sheet]
        header, units = rows[0], rows[1]
        owner = None
        curves = {}
        for column in sorted(header):
            text = header[column]
            if isinstance(text, str) and text.strip() in labels:
                owner = text.strip()
            match = _CLEAN_LINE.fullmatch(str(text).strip())
            if owner != label or match is None:
                continue
            if units.get(column) != "Ma" or units.get(column + 1) != "Cd x10^4":
                raise ValueError(f"{sheet}: unexpected columns at {text}")
            points = [
                (row[column], row[column + 1] * COUNT)
                for row in rows[2:]
                if isinstance(row.get(column), float)
                and isinstance(row.get(column + 1), float)
            ]
            curves[float(match.group(1))] = np.array(points)
        out[name] = curves
    points = sum(len(c) for curves in out.values() for c in curves.values())
    lines = sum(len(curves) for curves in out.values())
    if (points, lines) != (EXPECTED_POINTS, EXPECTED_CURVES):
        raise ValueError(
            f"workbook gives {points} points on {lines} curves, "
            f"expected {EXPECTED_POINTS} on {EXPECTED_CURVES}"
        )
    return out


class Case:
    """One Obert type with its aerox record and the model without the term."""

    def __init__(self, icao: str, margin: float):
        aircraft = load_aircraft(icao)
        expression = build_drag_model(aircraft).expression()
        self.released = replace(expression, drag_rise_onset_mach=None)
        self.mref = float(aircraft.drag.reference_mach)
        self.re_ref = float(aircraft.drag.reference_reynolds_per_m)
        self.mmo = float(aircraft.mmo)
        self.onset = max(self.mref, self.mmo - margin)

    def model(self, cl, mach):
        mach = np.asarray(mach, dtype=float)
        return self.released.cd(cl, mach, self.re_ref * mach / self.mref)

    def term(self, mach):
        """Drag-rise term for K = 1."""

        return np.maximum(np.asarray(mach, dtype=float) - self.onset, 0.0) ** 3


def fit_grid(curves, margin: float) -> list[dict]:
    """Rise target and K = 1 basis on the Mach grid of each curve."""

    out = []
    for name, lines in curves.items():
        case = Case(TYPES[name][2], margin)
        for cl, points in lines.items():
            machs = np.unique(points[:, 0])
            cds = np.array([points[points[:, 0] == m, 1].mean() for m in machs])
            if case.mref < machs.min() - 1e-3:
                continue
            top = min(machs.max(), case.mmo)
            grid = np.arange(case.mref, top + 1e-9, STEP)
            if machs.max() >= case.mmo - 1e-3:
                grid = np.unique(np.r_[grid[grid < case.mmo - 1e-6], case.mmo])
            measured = np.interp(grid, machs, cds)
            measured0 = np.interp(case.mref, machs, cds)
            model = case.model(cl, grid)
            model0 = case.model(cl, case.mref)
            out.append(
                dict(
                    type=name,
                    mach=grid,
                    measured=measured,
                    model=model,
                    rise=(measured - measured0) - (model - model0),
                    basis=case.term(grid) - case.term(case.mref),
                    at_mmo=np.abs(grid - case.mmo) < 1e-9,
                )
            )
    return out


def fit(grid: list[dict], leave_out: str | None = None) -> float:
    rows = [g for g in grid if g["type"] != leave_out]
    counts = {}
    for g in rows:
        counts[g["type"]] = counts.get(g["type"], 0) + len(g["mach"])
    num = sum(np.sum(g["basis"] * g["rise"]) / counts[g["type"]] for g in rows)
    den = sum(np.sum(g["basis"] ** 2) / counts[g["type"]] for g in rows)
    return max(num / den, 0.0)


def scores(grid: list[dict], k: float) -> dict[str, tuple[float, float, float]]:
    """Per type: RMS rise error in counts, and model/measured CD at MMO."""

    out = {}
    for name in TYPES:
        rows = [g for g in grid if g["type"] == name]
        error = np.concatenate([k * g["basis"] - g["rise"] for g in rows])
        mmo = [
            (
                g["model"][g["at_mmo"]],
                g["measured"][g["at_mmo"]],
                g["basis"][g["at_mmo"]],
            )
            for g in rows
            if g["at_mmo"].any()
        ]
        before = after = np.nan
        if mmo:
            model, measured, basis = (np.concatenate(v) for v in zip(*mmo))
            before = float(np.mean(model / measured))
            after = float(np.mean((model + k * basis) / measured))
        out[name] = (float(np.sqrt(np.mean(error**2)) / COUNT), before, after)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    margin = W.DRAG_RISE_ONSET_MARGIN
    current = W.DRAG_RISE_COEFFICIENT
    grid = fit_grid(obert_curves(), margin)
    k = fit(grid)
    if args.check:
        if abs(k - current) > TOLERANCE:
            print(
                f"DRAG_RISE_COEFFICIENT {current:g} differs from the fit {k:.2f} "
                f"by more than {TOLERANCE}"
            )
            return 1
        print(
            f"DRAG_RISE_COEFFICIENT {current:g} matches the fit {k:.2f} within {TOLERANCE}"
        )
        return 0
    loto = [fit(grid, name) for name in TYPES]
    print(f"onset margin G = {margin}")
    print(f"fit:     K = {k:.2f}")
    print(f"leave one type out: K = {min(loto):.2f} to {max(loto):.2f}")
    print(f"current: K = {current:g}")
    print()
    without = scores(grid, 0.0)
    with_term = scores(grid, current)
    print("type       record  rise RMS (counts)    model/measured CD at MMO")
    print("                   without  with K      without  with K")
    for name, (_, _, icao) in TYPES.items():
        rms0, ratio0, _ = without[name]
        rms1, _, ratio1 = with_term[name]
        print(
            f"{name:10s} {icao:6s}  {rms0:7.1f}  {rms1:6.1f}      "
            f"{ratio0:7.3f}  {ratio1:6.3f}"
        )
    print(
        f"{'mean':17s}  {np.mean([v[0] for v in without.values()]):7.1f}  "
        f"{np.mean([v[0] for v in with_term.values()]):6.1f}      "
        f"{np.nanmean([v[1] for v in without.values()]):7.3f}  "
        f"{np.nanmean([v[2] for v in with_term.values()]):6.3f}"
    )
    print("The 737-300 curves end below MMO and have no ratio at MMO.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
