#!/usr/bin/env python3
"""Fit the thrust lapse constants of ``aerox.models.thrust.rating``.

The lapse is ``K delta0 [1 - a M^P - 3 softplus(theta0 - TR) / (1.5 + M)]``
with ``a = A0 + A1 (BPR - 5) delta + A2 (1 - delta)``. The five constants are a
least-squares fit in log space to three groups of data, each with the same
total weight:

- 127 published maximum cruise points
  (``src/aerox/data/engines/engine_max_cruise.csv``), with the take-off thrust
  and bypass ratio of that table, divided by the cruise factor and the climb
  factor of the model;
- the sea-level take-off lapse as implemented in OpenAP ``thrust.py``,
  at Mach 0.1 to 0.4 and bypass ratios 4 to 12;
- the Mach-number shape of the maximum-climb thrust of five open engine decks
  (``sources/engines/deck-thrust-shapes.tsv``, rows with ``fit = yes`` at or
  above ``--deck-min-altitude``), with an assumed bypass ratio of 6.

Two physical conditions are penalties of the fit, for Mach 0.2 to 0.9, 0 to
11,000 m and bypass ratios 4, 8 and 12: the lapse is not negative, and in the
flight envelope (Mach at most 0.45 + 0.45 h / 7,600 m) it does not increase
with altitude at a fixed Mach number.

The script prints the constants and the errors per group, with the cruise
points also as leave-one-family-out errors. ``--check`` fits once and fails
when a constant in ``rating.py`` differs from the fit by more than ``TOLERANCE``.
Run from the repository root::

    uv run tools/fit_thrust_lapse.py
    uv run tools/fit_thrust_lapse.py --check
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from aerox.models.thrust import rating as R

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CRUISE_POINTS = PROJECT_ROOT / "src/aerox/data/engines/engine_max_cruise.csv"
DECK_SHAPES = PROJECT_ROOT / "sources/engines/deck-thrust-shapes.tsv"
NAMES = ("LAPSE_A0", "LAPSE_A1", "LAPSE_A2", "LAPSE_P", "LAPSE_TR")
START = (0.6, 0.03, -0.2, 0.8, 0.95)
# Absolute tolerance of --check; the constants in rating.py have four decimals.
TOLERANCE = 2e-3
DECK_BYPASS_RATIO = 6.0
DECK_MIN_ALTITUDE_FT = 15_000
TAKEOFF_MACH = np.linspace(0.1, 0.4, 7)
TAKEOFF_BYPASS_RATIO = np.arange(4.0, 13.0)
CHECK_H = np.linspace(0.0, 11_000.0, 23)[:, None]
CHECK_MACH = np.linspace(0.2, 0.9, 15)[None, :]
CHECK_BYPASS_RATIO = (4.0, 8.0, 12.0)
ENVELOPE = CHECK_MACH <= 0.45 + 0.45 * CHECK_H / 7_600.0


def read(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        lines = (line for line in stream if not line.startswith("#"))
        return list(csv.DictReader(lines, delimiter=delimiter))


def openap_takeoff_lapse(mach, bypass_ratio):
    """Sea-level take-off lapse as implemented in OpenAP thrust.py."""
    g0 = 0.0606 * bypass_ratio + 0.6337
    z = 0.9106 - 1.7736 + 1.8697
    x = 0.1377 - 0.4374 + 1.3003
    a = -0.4327 + 1.3855 + 0.0472
    return (
        a
        - 0.377
        * (1 + bypass_ratio)
        / np.sqrt((1 + 0.82 * bypass_ratio) * g0)
        * z
        * mach
        + (0.23 + 0.19 * np.sqrt(bypass_ratio)) * x * mach**2
    )


def lapse(p, mach, h, bypass_ratio):
    delta, theta = R.atmosphere(h)
    return R.lapse(mach, delta, theta, bypass_ratio, constants=tuple(p))


def climb_factor(h):
    return 1 - R.MCL_DELTA_FACTOR * R.atmosphere(h)[0]


class Data:
    def __init__(self, deck_min_altitude_ft: float = DECK_MIN_ALTITUDE_FT):
        rows = read(CRUISE_POINTS)
        self.family = np.array([r["family"] for r in rows])
        self.takeoff = np.array([float(r["takeoff_thrust_lbf"]) for r in rows])
        self.bpr = np.array([float(r["bypass_ratio"]) for r in rows])
        self.cruise = np.array([float(r["max_cruise_thrust_lbf"]) for r in rows])
        self.mach = np.array([float(r["mach"]) for r in rows])
        self.h = np.array([float(r["altitude_ft"]) for r in rows]) * R._FT
        m, b = np.meshgrid(TAKEOFF_MACH, TAKEOFF_BYPASS_RATIO)
        self.to_mach, self.to_bpr = m.ravel(), b.ravel()
        self.to_target = openap_takeoff_lapse(self.to_mach, self.to_bpr)
        decks = read(DECK_SHAPES, "\t")
        self.decks = {}
        for use in ("yes", "no"):
            sel = [
                r
                for r in decks
                if r["fit"] == use and float(r["altitude_ft"]) >= deck_min_altitude_ft
            ]
            self.decks[use] = {
                key: np.array([float(r[key]) for r in sel])
                for key in ("altitude_ft", "mach", "mach_ref", "thrust_ratio")
            }
        self.decks["no"]["bpr"] = np.full(len(self.decks["no"]["mach"]), 24.0)


def cruise_residual(p, d: Data, mask):
    model = (
        d.takeoff[mask]
        * climb_factor(d.h[mask])
        * R.MCR_FACTOR
        * lapse(p, d.mach[mask], d.h[mask], d.bpr[mask])
    )
    return np.log(model / d.cruise[mask])


def takeoff_residual(p, d: Data):
    model = lapse(p, d.to_mach, 0.0 * d.to_mach, d.to_bpr)
    return np.log(model / d.to_target)


def deck_residual(p, deck, bypass_ratio=DECK_BYPASS_RATIO):
    h = deck["altitude_ft"] * R._FT
    bpr = deck.get("bpr", bypass_ratio)
    ratio = lapse(p, deck["mach"], h, bpr) / lapse(p, deck["mach_ref"], h, bpr)
    return np.log(ratio / deck["thrust_ratio"])


def physical_penalty(p):
    """Negative lapse, and a rise with altitude at a fixed Mach in the envelope."""
    out = []
    for bpr in CHECK_BYPASS_RATIO:
        value = lapse(p, CHECK_MACH, CHECK_H, bpr)
        rise = np.diff(np.log(np.maximum(value, 1e-3)), axis=0)
        inside = ENVELOPE[1:] & ENVELOPE[:-1]
        out += [
            10 * np.maximum(-value, 0).ravel(),
            20 * (np.maximum(rise, 0) * inside).ravel(),
        ]
    return np.concatenate(out)


def fit(d: Data, mask=None, bypass_ratio=DECK_BYPASS_RATIO):
    mask = np.ones(len(d.cruise), bool) if mask is None else mask
    deck = d.decks["yes"]
    n = mask.sum()

    def residual(p):
        out = np.concatenate(
            [
                cruise_residual(p, d, mask),
                takeoff_residual(p, d) * np.sqrt(n / len(d.to_mach)),
                deck_residual(p, deck, bypass_ratio) * np.sqrt(n / len(deck["mach"])),
                physical_penalty(p),
            ]
        )
        return np.nan_to_num(out, nan=10.0)

    return least_squares(residual, START, x_scale="jac").x


def leave_one_family_out(d: Data):
    out = np.empty(len(d.cruise))
    for family in np.unique(d.family):
        test = d.family == family
        out[test] = cruise_residual(fit(d, ~test), d, test)
    return np.exp(out)


def summary(label, ratio):
    ratio = np.asarray(ratio)
    return (
        f"{label}: n={len(ratio)} median {np.median(ratio):.3f} "
        f"mean |r-1| {np.mean(abs(ratio - 1)):.3f} max |r-1| {np.max(abs(ratio - 1)):.3f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--deck-min-altitude", type=float, default=DECK_MIN_ALTITUDE_FT)
    parser.add_argument("--deck-bypass-ratio", type=float, default=DECK_BYPASS_RATIO)
    parser.add_argument("--no-lofo", action="store_true", help="skip the LOFO errors")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    d = Data(args.deck_min_altitude)
    p = fit(d, bypass_ratio=args.deck_bypass_ratio)
    current = np.array([getattr(R, name) for name in NAMES])
    if args.check:
        bad = [
            f"{n} {c:.4f} (fit {v:.4f})"
            for n, c, v in zip(NAMES, current, p)
            if abs(c - v) > TOLERANCE
        ]
        if bad:
            print("thrust lapse constants differ from the fit: " + ", ".join(bad))
            return 1
        print(f"thrust lapse constants match the fit within {TOLERANCE}")
        return 0
    print("fit:     " + "  ".join(f"{n}={v:.4f}" for n, v in zip(NAMES, p)))
    print("current: " + "  ".join(f"{n}={v:.4f}" for n, v in zip(NAMES, current)))
    print(summary("cruise points", np.exp(cruise_residual(p, d, slice(None)))))
    if not args.no_lofo:
        print(summary("cruise points, leave one family out", leave_one_family_out(d)))
    print(summary("take-off lapse", np.exp(takeoff_residual(p, d))))
    print(f"largest physical penalty: {np.max(physical_penalty(p)):.4f}")
    print(
        summary(
            "deck shapes (fit)",
            np.exp(deck_residual(p, d.decks["yes"], args.deck_bypass_ratio)),
        )
    )
    print(
        summary(
            "N3 deck shape (BPR 24, not fitted)",
            np.exp(deck_residual(p, d.decks["no"])),
        )
    )
    h = 35_000 * R._FT
    mach = np.array([0.6, 0.7, 0.75, 0.8, 0.85, 0.9])
    trend = lapse(p, mach, h, args.deck_bypass_ratio)
    print(
        "Mach trend at 35,000 ft, ratio to Mach 0.80: "
        + "  ".join(f"M{m:.2f} {t:.3f}" for m, t in zip(mach, trend / trend[3]))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
